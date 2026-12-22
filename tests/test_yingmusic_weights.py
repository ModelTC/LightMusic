"""YingMusic LoRA and resume checks on a small CPU model."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    raise unittest.SkipTest('Requires PyTorch')

from torch import nn

from music_cover.yingmusic_training import checkpoint
from music_cover.yingmusic_training.weights import (
    configure,
    export_weights,
    merge_adapter,
)


def tiny_core():
    core = nn.Module()
    core.length_regulator = nn.Linear(4, 4)
    core.cfm = nn.Module()
    core.cfm.estimator = estimator = nn.Module()
    estimator.register_buffer('input_pos', torch.arange(16))
    estimator.transformer = nn.Module()
    layers = estimator.transformer.layers = nn.ModuleList()
    for _ in range(17):
        layer = nn.Module()
        layer.attention = nn.Module()
        layer.attention.wqkv = nn.Linear(4, 12, bias=False)
        layer.attention.wo = nn.Linear(4, 4, bias=False)
        layers.append(layer)
    return core


def project(core, x):
    attn = core.cfm.estimator.transformer.layers[0].attention
    return attn.wo(attn.wqkv(x)[..., :4])


class YingMusicWeights(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.base = self.out / 'base.pt'
        self.original = tiny_core()
        self.state = {k: v.state_dict() for k, v in self.original.named_children()}
        torch.save({'net': self.state}, self.base)

    def test_strict_base_validation(self):
        for invalid in ('missing', 'extra', 'shape', 'nan'):
            payload = torch.load(self.base, weights_only=True)
            state = payload['net']['cfm']
            if invalid == 'missing':
                del state['estimator.input_pos']
            elif invalid == 'extra':
                state['unknown'] = torch.ones(1)
            elif invalid == 'shape':
                state['estimator.input_pos'] = torch.arange(15)
            else:
                payload['net']['length_regulator']['bias'].fill_(float('nan'))
            path = self.out / 'corrupt.pt'
            torch.save(payload, path)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                configure(tiny_core(), path, rank=2)

    def test_frozen_base_and_matching_exports(self):
        core = tiny_core()
        info = configure(core, self.base, 2, 4)
        self.assertEqual(len(info['targets']), 34)
        self.assertEqual(info['trainable'], 17 * 2 * (4 + 12 + 4 + 4))
        x = torch.randn(5, 4)
        baseline = project(self.original, x)
        torch.testing.assert_close(project(core, x), baseline, atol=0, rtol=0)
        for k, p in core.named_parameters():
            self.assertEqual(p.requires_grad, k.endswith(('.lora_A', '.lora_B')))
        opt = torch.optim.SGD([p for p in core.parameters() if p.requires_grad], lr=0.05)
        project(core, x).square().sum().backward()
        opt.step()
        updated = project(core, x)
        self.assertFalse(torch.allclose(updated, baseline))
        for k, value in self.original.state_dict().items():
            torch.testing.assert_close(core.state_dict()[k], value, atol=0, rtol=0)
        core.cfm.register_buffer('_inv_sigma_running', torch.ones(128))
        files = export_weights(core, self.out, 'base-hash', 1)
        torch.testing.assert_close(project(core, x), updated, atol=0, rtol=0)
        merged = torch.load(files['model'], weights_only=True)['net']
        restored = tiny_core()
        for key, module in restored.named_children():
            module.load_state_dict(merged[key], strict=True)
        torch.testing.assert_close(project(restored, x), updated)
        payload = torch.load(files['adapter'], weights_only=True)
        self.assertEqual(len(payload['adapter']), 68)
        torch.testing.assert_close(merge_adapter(self.state, payload, 'base-hash'), merged)
        with self.assertRaisesRegex(ValueError, 'official'):
            merge_adapter(self.state, payload, 'other-hash')
        payload['adapter'].popitem()
        with self.assertRaisesRegex(ValueError, 'targets'):
            merge_adapter(self.state, payload, 'base-hash')
        torch.testing.assert_close(project(self.original, x), baseline, atol=0, rtol=0)

    @patch('torch.cuda.get_rng_state', return_value=torch.zeros(1, dtype=torch.uint8))
    @patch('torch.cuda.set_rng_state')
    def test_resume_restores_lora_optimizer_and_rng(self, set_rng, get_rng):
        contract = {'base_sha256': 'base'}
        net = tiny_core()
        configure(net, self.base, 2, 4)
        net.cfm.register_buffer('_inv_sigma_running', torch.rand(128))
        opt = torch.optim.AdamW(net.parameters())
        x = torch.randn(2, 4)
        project(net, x).square().sum().backward()
        opt.step()
        checkpoint.save(self.out, net, opt, contract, 1, 0)
        expected_random = torch.rand(3)
        restored = tiny_core()
        configure(restored, self.base, 2, 4)
        other = torch.optim.AdamW(restored.parameters())
        with self.assertRaisesRegex(ValueError, 'Resume'):
            checkpoint.restore(self.out, restored, other, {}, 0)
        self.assertEqual(checkpoint.restore(self.out, restored, other, contract, 0), 1)
        torch.testing.assert_close(torch.rand(3), expected_random)
        torch.testing.assert_close(net.state_dict(), restored.state_dict())
        torch.testing.assert_close(opt.state_dict(), other.state_dict())
        set_rng.assert_called_once()
