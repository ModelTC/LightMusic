"""Exercise actual material validation, stage 00 and the review package."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from music_cover import pipeline
from music_cover.backends import package
from music_cover.common.io import write_json
from music_cover.common.paths import RunPaths
from music_cover.modules import delivery, style_generation


class LyricsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / 'run'
        self.audio = self.root / 'audio.wav'
        sf.write(self.audio, np.full(48000, 0.05, dtype='float32'), 48000)
        self.text = self.root / 'words.lrc'
        self.text.write_text('[ar:Demo]\n[00:00.40]hello\n', encoding='utf-8')

    def launch(self, *options):
        argv = ['pipeline', '--run', str(self.run_dir), '--until', '00',
                '--song', str(self.audio), '--reference', str(self.audio), *options]
        with patch('sys.argv', argv):
            pipeline.main()
        return json.loads((self.run_dir / 'stage_state.json').read_text())['stages']['00_prepare']

    def test_original_without_lyrics_and_resuming_with_and_without_file(self):
        config = self.root / 'task.json'
        write_json(config, {'request': {'arrangement': 'original'}})
        first = self.launch('--config', str(config))
        self.assertNotIn('lyrics', first['outputs'])
        self.assertFalse(list(self.run_dir.rglob('lyrics.txt')))
        self.assertEqual(first['attempt'], self.launch()['attempt'])
        second = self.launch('--lyrics', str(self.text))
        self.assertIn('lyrics', second['outputs'])
        self.assertNotEqual(first['fingerprint'], second['fingerprint'])
        cleared = self.launch('--lyrics', '')
        self.assertNotIn('lyrics', cleared['outputs'])
        self.assertEqual(first['fingerprint'], cleared['fingerprint'])
        self.assertNotIn('lyrics', json.loads((self.run_dir / 'request.json').read_text()))

    def test_required_generated_inputs_and_invalid_optional_path(self):
        for args, message in [
            (['--style', 'pop'], '--lyrics is required'),
            (['--arrangement', 'generated', '--style', 'pop'], '--lyrics is required'),
            (['--arrangement', 'generated', '--lyrics', str(self.text)], '--style is required'),
            (['--arrangement', 'original', '--lyrics', str(self.root / 'missing')], 'File does not exist')
        ]:
            with self.subTest(args=args), patch('sys.stderr', new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit):
                    self.launch(*args)
                self.assertIn(message, err.getvalue())

    def test_generated_arrangement_uses_cleaned_text(self):
        self.launch('--arrangement', 'generated', '--lyrics', str(self.text), '--style', 'pop')
        cleaned, = self.run_dir.rglob('lyrics.txt')
        params = dict(style='pop', seed=42, memory_budget_gib=24)
        style_generation.run(SimpleNamespace(execute=lambda *args: None), self.root,
                             {'lyrics': cleaned, 'score': self.root / 'score.abc'}, params)
        request = json.loads((self.root / 'generation_request.json').read_text())
        self.assertEqual(request['lyrics'], '[Verse]\nhello\n')

    def test_review_only_includes_provided_lyrics(self):
        # Package the actual prepared file, regardless of a stale request path.
        source = self.root / 'stems'
        (source / 'audio').mkdir(parents=True)
        for role in ('lead_vocals', 'backing_vocals', 'instrumental'):
            (source / 'audio' / f'{role}.wav').write_bytes(self.audio.read_bytes())
        write_json(source / 'stems.json', {'duration_s': 1, 'stems': {}})
        write_json(source / 'midi.json', {'tracks': {}})
        write_json(self.root / 'evaluation.json', {'audio_comparison': {}})
        ctx = SimpleNamespace(request=dict(arrangement='original', transpose='0', review=True),
                              state={'stages': {}}, paths=RunPaths(self.root, self.run_dir),
                              config={'05_voice_conversion': {'backend': 'seed_vc'}})
        inputs = {'00_prepare/source': self.audio, '01_source_score/score': source / 'score.abc',
                  '06_mix/final': self.audio, '07_stem_separation/stems.json': source / 'stems.json',
                  '08_final_score/transcription_summary.json': source / 'transcription_summary.json',
                  '09_stem_midi/midi.json': source / 'midi.json',
                  '10_evaluation/evaluation.json': self.root / 'evaluation.json'}
        for role in ('vocal_post_gain', 'instrumental_post_gain', 'backing_post_gain', 'residual'):
            inputs['06_mix/' + role] = self.audio

        def execute(env, operation, folder, flag, path):
            if operation == 'review_package':
                package.build_review_package(json.loads(path.read_text()), folder)

        ctx.execute = execute
        for supplied in (False, True):
            out = self.root / str(supplied)
            out.mkdir()
            if supplied:
                inputs['00_prepare/lyrics'] = self.text
                ctx.request['lyrics'] = str(self.root / 'old.txt')
            with patch.object(package, 'ROOT', self.root), patch.object(delivery, 'build_delivery'):
                delivery.run(ctx, out, inputs, {})
            review = out / 'review'
            self.assertEqual((review / 'lyrics_input.txt').exists(), supplied)
            for name in ('README.txt', 'index.html'):
                self.assertEqual('lyrics_input.txt' in (review / name).read_text(), supplied)
            with ZipFile(review / 'midi_bundle.zip') as archive:
                self.assertEqual('lyrics_input.txt' in archive.namelist(), supplied)
                if supplied:
                    self.assertEqual(archive.read('lyrics_input.txt'), self.text.read_bytes())
