"""YingMusic clip preparation, cache checks, and reproducible prompt selection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf

from music_cover.yingmusic import assets
from music_cover.yingmusic_training.dataset import FeatureDataset, collate_pairs
from music_cover.yingmusic_training.prepare import prepare


def fake_features(session, waveform):
    frames = len(waveform)
    samples = round(frames * 16000 / 44100)
    f0 = np.full(samples // 160 + 1, 220, np.float32)
    f0[1] = 1168
    values = {
        'f0': f0,
        'style': np.ones(192, np.float32),
        'mel': np.zeros((128, frames // 512), np.float32),
        'whisper': np.ones((samples // 320 + 1, 768), np.float32),
    }
    return values, samples


class YingMusicDatasetTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.output = root / 'features'
        self.input = root / 'clips'
        self.input.mkdir()
        self.manifest = self.output / '00_manifest/train.jsonl'
        loader = patch('music_cover.backends.yingmusic_svc.YingMusicSession')
        self.addCleanup(loader.stop)
        session = loader.start().return_value
        session.bundle = (None,) * 6 + ({'sampling_rate': 44100, 'num_mels': 128, 'hop_size': 512},)
        session.info = {'upstream_commit': assets()['source']['revision']}
        encoder = patch('music_cover.yingmusic_training.prepare.extract', fake_features)
        encoder.start()
        self.addCleanup(encoder.stop)

    def write(self, name, seconds, frequency):
        signal = np.sin(2 * np.pi * frequency * np.arange(16000 * seconds) / 16000)
        path = self.input / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.stack([signal, signal], axis=1), 16000)

    def prepare(self):
        self.write('a.wav', 6, 220)
        self.write('b.flac', 7, 240)
        self.write('more/a.wav', 3, 260)
        prepare(self.input, self.output, 'cuda')
        return FeatureDataset(self.output)

    def test_recursive_inputs_and_distinct_prompts(self):
        self.output.mkdir()
        data = self.prepare()
        self.assertEqual(len(data), 3)
        self.assertEqual(data.rows[2]['source_path'], 'more/a.wav')
        self.assertEqual(data.rows[2]['frames'], 3 * 44100)
        self.assertEqual(list(data._eligible(0)), [1])
        self.assertEqual(list(data._eligible(2)), [0, 1])
        data.rows[1]['text'] = 'Hello'
        data.rows[2]['text'] = 'hello!'
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in data.rows))
        self.assertEqual(list(FeatureDataset(self.output)._eligible(2)), [0])
        with self.assertRaisesRegex(ValueError, 'empty output'):
            prepare(self.input, self.output, 'cuda')

    def test_reject_unusable_pairs_without_publishing_cache(self):
        self.write('a.wav', 16, 220)
        with self.assertRaisesRegex(ValueError, 'at least two'):
            prepare(self.input, self.output, 'cuda')
        self.write('b.wav', 16, 240)
        with self.assertRaisesRegex(ValueError, 'context'):
            prepare(self.input, self.output, 'cuda')
        self.write('a.wav', 3, 220)
        self.write('b.wav', 3, 220)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            prepare(self.input, self.output, 'cuda')
        self.write('b.wav', 3, 0)
        with self.assertRaisesRegex(ValueError, 'Silent'):
            prepare(self.input, self.output, 'cuda')
        self.assertFalse(self.output.exists())

    def test_manifest_and_feature_integrity(self):
        data = self.prepare()
        data.rows[0]['split'] = 'test'
        self.manifest.write_text(''.join(json.dumps(row) + '\n' for row in data.rows))
        with self.assertRaisesRegex(ValueError, 'metadata'):
            FeatureDataset(self.output)
        spec = self.output / '00_manifest/feature_spec.json'
        spec.write_text(spec.read_text().replace('float32', 'float16'))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            FeatureDataset(self.output)

    def test_native_lengths_pitch_mask_and_resume(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Tensor loading requires PyTorch')
        data = self.prepare()
        ref, target = data[2]
        self.assertEqual(FeatureDataset(self.output)[0, 2][0]['id'], ref['id'])
        self.assertNotEqual(data[1, 2][0]['id'], ref['id'])
        self.assertEqual(target['f0'][:3].tolist(), [220, 0, 220])
        self.assertEqual(target['whisper'].shape, (151, 768))
        self.assertEqual(target['style'].dtype, torch.float32)
        pairs = collate_pairs([data[0], data[2]])
        self.assertNotEqual(pairs[0][1]['mel'].shape, pairs[1][1]['mel'].shape)
        path = self.output / data.rows[2]['feature_path']
        with np.load(path) as bundle:
            self.assertEqual(bundle['f0'][1], 1168)
        path.write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            data[2]
