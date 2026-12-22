"""CPU tests with the pinned YingMusic modules and a tiny DiT."""

import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    raise unittest.SkipTest('YingMusic training requires PyTorch')

import yaml

from music_cover.yingmusic_training.model import build_networks
from music_cover.yingmusic_training.weights import configure

PROJECT = Path(__file__).resolve().parents[1] / 'third_party/YingMusic-SVC'
CONFIG = PROJECT / 'configs/YingMusic-SVC.yml'


def clip(name, frames):
    return {
        'id': name,
        'mel': torch.randn(128, frames),
        'f0': torch.full((frames + 2,), 215.0),
        'whisper': torch.randn(frames // 2 + 1, 768),
        'style': torch.randn(192),
    }


@unittest.skipUnless(CONFIG.is_file(), 'Initialize the YingMusic-SVC submodule')
class YingMusicForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Seed-VC and YingMusic both import the top-level "modules" namespace.
        other = {k: v for k, v in sys.modules.items() if k == 'modules' or k.startswith('modules.')}
        for key in other:
            del sys.modules[key]
        sys.path.insert(0, str(PROJECT))

        def restore():
            sys.path.remove(str(PROJECT))
            for key in list(sys.modules):
                if key == 'modules' or key.startswith('modules.'):
                    del sys.modules[key]
            sys.modules.update(other)

        cls.addClassCleanup(restore)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cfg = yaml.safe_load(CONFIG.read_text())
        cfg['model_params']['DiT'].update(
            hidden_dim=32, num_heads=4, depth=3, content_dim=32, class_dropout_prob=0.0
        )
        cfg['model_params']['length_regulator'].update(channels=32, sampling_ratios=[1])
        cls.config = Path(tmp.name) / 'small.yml'
        cls.config.write_text(yaml.safe_dump(cfg))

    def setUp(self):
        torch.manual_seed(123)
        self.net = build_networks(PROJECT, self.config)
        base = self.config.with_suffix('.pt')
        torch.save({'net': {k: v.state_dict() for k, v in self.net.named_children()}}, base)
        configure(self.net, base, rank=2)
        self.net.setup(batch_size=2, max_length=24)
        self.batch = [(clip('r1', 5), clip('t1', 7)), (clip('r2', 6), clip('t2', 4))]

    def test_alignment_style_and_target_only_gradients(self):
        predictions = []
        aligned = []

        def observe(module, args, kwargs, prediction):
            self.assertIs(kwargs['mask_content'], False)
            self.assertEqual(args[2].tolist(), [12, 10])
            self.assertEqual(kwargs['style_r'].shape, (2, 12, 192))
            for i, (ref, target) in enumerate(self.batch):
                torch.testing.assert_close(args[4][i], ref['style'])
            prediction.retain_grad()
            predictions.append(prediction)

        def inputs(module, args, kwargs):
            self.assertFalse(module.training)
            aligned.append((kwargs['ylens'].item(), kwargs['style'][0]))

        self.net.cfm.estimator.register_forward_hook(observe, with_kwargs=True)
        self.net.length_regulator.register_forward_pre_hook(inputs, with_kwargs=True)
        self.net(self.batch).backward()
        self.assertEqual([n for n, _ in aligned], [5, 7, 6, 4])
        for i, (_, style) in enumerate(aligned):
            torch.testing.assert_close(style, self.batch[i // 2][0]['style'])
        grad = predictions[0].grad
        for i, (start, end) in enumerate([(5, 12), (6, 10)]):
            self.assertFalse(grad[i, :, :start].any())
            self.assertTrue(grad[i, :, start:end].any())
            self.assertFalse(grad[i, :, end:].any())
        self.assertTrue(torch.isfinite(self.net.cfm._inv_sigma_running).all())
        for key, param in self.net.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, key)
                self.assertTrue(torch.isfinite(param.grad).all(), key)
            else:
                self.assertIsNone(param.grad, key)

    def test_empty_or_oversized_targets_are_rejected(self):
        for n in (0, 20):
            with self.subTest(frames=n), self.assertRaisesRegex(ValueError, 'length'):
                self.net([(clip('ref', 5), clip('target', n))])
