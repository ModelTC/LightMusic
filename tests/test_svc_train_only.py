"""Opt-in single-split SVC training. No models or GPU are required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

from music_cover import svc_training as svc
from music_cover.audio import sha256


class TrainOnlyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / 'source'
        self.src.mkdir()
        clip = self.src / 'clip.wav'
        sf.write(clip, np.sin(np.arange(44100) * .03) * .2, 44100, subtype='PCM_24')
        ref = self.root / 'ref.wav'
        sf.write(ref, np.zeros(44100), 44100)
        self.row = dict(path='clip.wav', group='song', split='train', sha256=sha256(clip))
        self.m = dict(voice_id='artist', split_policy='train_only',
                      reference_sha256=sha256(ref), clips=[self.row])
        self.c = dict(voice_id='artist', version='v1', reference=str(ref),
                      split_policy='train_only', source_dataset=str(self.src),
                      dataset_dir=str(self.root/'features'),
                      training=dict(max_steps=2, save_every=1, learning_rate=.0001, batch_size=1))
        self.write_source()

    def write_source(self):
        (self.src/'manifest.json').write_text(json.dumps(self.m))

    def test_needs_explicit_opt_in_on_both_sides(self):
        svc.source_manifest(self.c)
        with self.assertRaisesRegex(ValueError, 'agree'):
            svc.source_manifest(dict(self.c, split_policy='held_out'))
        self.m.pop('split_policy')
        self.write_source()
        with self.assertRaisesRegex(ValueError, 'agree'):
            svc.source_manifest(self.c)
        self.c.pop('split_policy')
        with self.assertRaisesRegex(ValueError, 'train/validation/test'):
            svc.source_manifest(self.c)

    def test_rejects_invalid_train_only_sources(self):
        for clips in ([], [self.row, self.row], [dict(self.row, split='test')],
                      [dict(self.row, split='prompt')], [dict(self.row, sha256='changed')],
                      [dict(self.row, path='../ref.wav', sha256=self.m['reference_sha256'])]):
            with self.subTest(clips=clips), self.assertRaises(ValueError):
                self.m['clips'] = clips
                self.write_source()
                svc.source_manifest(self.c)

    def test_no_validation_data_or_placeholder(self):
        config = self.root/'config.yaml'
        config.write_text(yaml.safe_dump(self.c))
        loaded = svc.load_config(config)
        template = self.root / 'third_party/so-vits-svc/configs_template/config_template.json'
        template.parent.mkdir(parents=True)
        template.write_text(json.dumps({
            'data': {'sampling_rate': 44100, 'hop_length': 512, 'validation_files': 'unused.txt'},
            'model': {'speech_encoder': 'vec768l12', 'ssl_dim': 768, 'gin_channels': 768,
                      'vocoder_name': 'nsf-hifigan'},
            'train': {},
        }))
        (self.root / 'src').symlink_to(svc.ROOT / 'src', target_is_directory=True)
        with patch.object(svc, 'ROOT', self.root), \
             patch.object(svc, 'check_assets', return_value={}), \
             patch('music_cover.backends.svc_train.prepare_features'):
            svc.prepare(loaded, self.root, self.root, None)
        features = Path(loaded['dataset_dir'])
        self.assertEqual({p.name for p in features.glob('*.txt')}, {'train.txt'})
        self.assertEqual((features/'train.txt').read_text().splitlines(),
                         [str(features/'train/artist/0000.wav')])
        self.assertNotIn('validation_files', json.loads((self.root/'model_config.json').read_text())['data'])
        self.assertEqual(svc.prepared(loaded)['split_policy'], 'train_only')
        (features/'train.txt').write_text('other.wav')
        with self.assertRaises(ValueError):
            svc.prepared(loaded)

    def test_normal_configs_still_require_validation(self):
        self.c.pop('split_policy')
        config = self.root/'config.yaml'
        config.write_text(yaml.safe_dump(self.c))
        with self.assertRaisesRegex(ValueError, 'validation'):
            svc.load_config(config)
