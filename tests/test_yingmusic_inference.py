"""Exercise model switches, strict base checks, and dry output publication on CPU."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from music_cover.backends import yingmusic_svc as backend

try:
    import torch
except ImportError:
    raise unittest.SkipTest('Requires PyTorch')

from test_yingmusic_weights import tiny_core

from music_cover.yingmusic_training.weights import configure, export_weights


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        model = tiny_core()
        self.model = model
        self.session = session = backend.YingMusicSession.__new__(backend.YingMusicSession)
        session.bundle = (dict(model.named_children()),)
        session.base = deepcopy({k: v.state_dict() for k, v in session.bundle[0].items()})
        self.base = self.path / 'base.pt'
        torch.save({'net': session.base}, self.base)
        session.base_sha = backend.sha256(self.base)
        session.official = session.selected = {'mode': 'zero_shot', 'step': 0}

    def test_merged_adapter_and_base_switches(self):
        train = tiny_core()
        configure(train, self.base, rank=2, alpha=4)
        with torch.no_grad():
            for param in train.parameters():
                if param.requires_grad:
                    param.uniform_(-0.2, 0.2)
        files = export_weights(train, self.path, self.session.base_sha, 15)
        session = self.session
        self.assertEqual(session.select(files['model'])['step'], 15)
        merged = deepcopy(self.model.state_dict())
        for _ in range(2):
            self.assertEqual(session.select(files['adapter'])['mode'], 'lora')
            torch.testing.assert_close(self.model.state_dict(), merged)
        self.assertEqual(session.select()['mode'], 'zero_shot')
        for key, module in self.model.named_children():
            torch.testing.assert_close(module.state_dict(), session.base[key])
        self.assertFalse(
            torch.equal(
                merged['cfm.estimator.transformer.layers.0.attention.wo.weight'],
                self.model.cfm.estimator.transformer.layers[0].attention.wo.weight,
            )
        )

    def test_bad_base_and_corrupt_checkpoint(self):
        session = self.session
        train = tiny_core()
        configure(train, self.base, rank=2)
        files = export_weights(train, self.path, 'wrong', 1)
        with self.assertRaisesRegex(ValueError, 'base'):
            session.select(files['model'])
        with self.assertRaisesRegex(ValueError, 'official'):
            session.select(files['adapter'])
        self.assertIsNone(session.selected)
        with self.assertRaisesRegex(ValueError, 'valid weights'):
            session.convert('source.wav', 'unused.wav')
        for payload in (
            {'step': 1, 'mode': 'full', 'net': session.base},
            {'step': 1, 'adapter': {}, 'optimizer': {}},
        ):
            torch.save(payload, self.path / 'unsupported.pt')
            with self.assertRaisesRegex(ValueError, 'LoRA'):
                session.select(self.path / 'unsupported.pt')
        damaged = deepcopy(session.base)
        damaged['length_regulator']['bias'][0] = float('nan')
        torch.save(
            {'step': 1, 'mode': 'lora', 'base_sha256': session.base_sha, 'net': damaged}, self.path / 'nan.pt'
        )
        with self.assertRaisesRegex(ValueError, 'Invalid YingMusic tensor'):
            session.select(self.path / 'nan.pt')
        session.select()
        self.assertEqual(session.selected['step'], 0)

    def test_sequential_dry_outputs(self):
        audio = self.path / 'input.wav'
        sf.write(audio, np.full(44100, 0.2), 44100)
        session = self.session
        session.reference = audio
        session.device = 'cpu'
        session.options = SimpleNamespace(semi_tone_shift=0, inference_cfg_rate=0.7)
        session.info = {}
        session.seed = 42
        session.bundle = (SimpleNamespace(cfm=SimpleNamespace(inference=lambda *args: None)),)

        def run(options, bundle, device):
            bundle[0].cfm.inference(torch.zeros(1, 80), None, torch.zeros(1, 20), None, None, 100)
            output = Path(options.output) / 'dry.wav'
            sf.write(output, torch.rand(44100).numpy() * 0.1, 44100)
            return output

        session.upstream = SimpleNamespace(run_inference=run)
        with patch.object(backend, 'synchronize'), patch.object(backend, 'allocator_record', return_value={}):
            reports = [session.convert(audio, self.path / f'{i}.wav') for i in range(2)]
        self.assertEqual(reports[0]['output']['sha256'], reports[1]['output']['sha256'])
        for report in reports:
            self.assertEqual(len(report['chunks']), 1)
            self.assertEqual(report['semitones'], 0)
            self.assertEqual(report['output']['frames'], 44100)
