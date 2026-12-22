"""CPU-only tests for YingMusic batch planning, native framing and SSH forwarding."""

import json
import shlex
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import batch_remote
import batch_voice_convert as batch
from batch_lm.convert import load_engines, render
from batch_lm.separate import RATE, digest
from music_cover.yingmusic import CHECKPOINT, CONFIG, LOCK


class YingMusicBatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for path in (CHECKPOINT, CONFIG, LOCK, 'input/song.wav', 'adapter.pt', 'model.pt'):
            file = self.root / path
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text(path)
        self.ref = self.root / 'ref.wav'
        sf.write(self.ref, np.full(RATE, 0.2), RATE)
        self.args = [
            'batch_voice_convert.py',
            '--backend',
            'yingmusic_svc',
            '--yingmusic-reference',
            str(self.ref),
        ]

    def config(self, *flags):
        with patch.object(batch, 'ROOT', self.root), patch('sys.argv', self.args + list(flags)):
            args = batch.parse()
            route, _ = batch.workflow(args, {}, 'yingmusic_svc')
            return dict(batch.voice_config('yingmusic_svc', args, {}, route), route=route)

    def test_joint_defaults_and_independent_models(self):
        cfg = self.config()
        self.assertEqual((cfg['route'], cfg['solo'], cfg['settings']['semitones']), ('joint', True, 0))
        self.assertEqual(cfg['model'], str(self.root / CHECKPOINT))
        self.assertIsNone(cfg['checkpoint'])
        self.assertEqual(set(batch.NAMES), {'rvc', 'svc'})
        adapter, model = self.root / 'adapter.pt', self.root / 'model.pt'
        cfg = self.config(
            '--yingmusic-adapter', str(adapter), '--both-strategy', 'separate', '--backing-model', str(model)
        )
        self.assertEqual(cfg['hashes']['adapter'], digest(adapter))
        self.assertIsNone(cfg['backing']['adapter'])
        self.assertEqual(cfg['backing']['checkpoint'], str(model))
        self.assertEqual(cfg['backing']['hashes']['model'], digest(model))

    def test_invalid_options_and_reference(self):
        for flags in [
            ('--model-path', 'm', '--yingmusic-adapter', 'a'),
            ('--no_index',),
            ('--speaker', 'x'),
            ('--range-reference', 'x'),
            ('--backing-config', 'c'),
            ('--vocal-mode', 'backing', '--backing-model', 'm', '--yingmusic-adapter', 'a'),
        ]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.config(*flags)
        for rate, shape in [(48000, RATE), (RATE, (RATE, 2)), (RATE, RATE - 1), (RATE, 25 * RATE + 1)]:
            sf.write(self.ref, np.full(shape, 0.2), rate)
            with self.assertRaisesRegex(ValueError, 'reference'):
                self.config()
        with patch('sys.argv', self.args), self.assertRaisesRegex(ValueError, 'yingmusic_svc'):
            batch.workflow(batch.parse(), {}, 'both')
        self.args = self.args[:3]
        with self.assertRaisesRegex(ValueError, '--yingmusic-reference'):
            self.config()

    def test_pitch_and_timbre_use_independent_references(self):
        pitch_ref = self.root / 'range.wav'
        sf.write(pitch_ref, np.full(RATE, 0.4), RATE)
        with patch('sys.argv', self.args + ['--transpose', 'auto', '--range-reference', str(pitch_ref)]):
            args = batch.parse()
        route, pitch = batch.workflow(args, {}, 'yingmusic_svc')
        with patch.object(batch, 'ROOT', self.root):
            cfg = batch.voice_config('yingmusic_svc', args, {}, route)
        self.assertEqual(pitch['reference_sha256'], digest(pitch_ref))
        self.assertEqual(cfg['hashes']['reference'], digest(self.ref))
        self.assertEqual(cfg['settings']['semitones'], 0)

    def test_merged_checkpoint_must_match_preflight(self):
        model = self.root / 'model.pt'
        cfg = self.config('--model-path', str(model))
        with patch('music_cover.backends.yingmusic_svc.YingMusicSession') as build, ExitStack() as stack:
            build.return_value.select.return_value = {'checkpoint': {'sha256': 'changed'}}
            with self.assertRaisesRegex(ValueError, 'weights changed'):
                load_engines(cfg, stack)
            build.return_value.select.assert_called_once_with(model)

    def test_silent_backing_skips_native_inference(self):
        cfg = self.config('--both-strategy', 'separate')
        source = self.root / 'backing.wav'
        output = self.root / 'converted.wav'
        sf.write(source, np.zeros((RATE, 2)), RATE)
        with patch('music_cover.backends.yingmusic_svc.YingMusicSession') as build, ExitStack() as stack:
            session = build.return_value
            session.select.return_value = {'checkpoint': {'sha256': cfg['hashes']['model']}}
            engines = load_engines(cfg, stack)
            self.assertIs(engines['lead'][0], engines['backing'][0])
            session.select.assert_called_once_with(None)
            info = engines['backing'][0].infer(source, output, cfg['settings'], 42)
            session.convert.assert_not_called()
            self.assertEqual(info['details']['native']['status'], 'silent')
            np.testing.assert_array_equal(sf.read(output)[0], np.zeros(RATE))

    def test_signature_tracks_reference_and_weights(self):
        defaults = self.root / 'configs/batch_voice.json'
        defaults.write_text(json.dumps({'input_dir': 'input', 'output_dir': 'out'}))

        def signature(*flags):
            with (
                patch.object(batch, 'ROOT', self.root),
                patch('sys.argv', self.args + list(flags)),
                patch('builtins.print'),
                patch.object(batch, 'run_batch', side_effect=StopIteration) as run,
            ):
                with self.assertRaises(StopIteration):
                    batch.main()
                cfg, jobs = run.call_args.args[3][0]
                self.assertEqual(cfg['backend'], 'yingmusic_svc')
                return jobs[0]['signature']

        before = signature()
        sf.write(self.ref, np.full(RATE, 0.1), RATE)
        after = signature()
        self.assertNotEqual(before, after)
        for flag, file in [('--yingmusic-adapter', 'adapter.pt'), ('--model-path', 'model.pt')]:
            path = self.root / file
            first = signature(flag, str(path))
            self.assertNotEqual(first, after)
            path.write_text('different weights')
            self.assertNotEqual(signature(flag, str(path)), first)

    def test_native_tail_and_audit(self):
        adapter = self.root / 'adapter.pt'
        cfg = self.config('--yingmusic-adapter', str(adapter), '--audit_dir', str(self.root / 'audit'))
        source = self.root / 'source.wav'
        sf.write(source, np.tile([0.2, 0.4], (RATE, 1)), RATE, subtype='FLOAT')
        with ExitStack() as stack:
            build = stack.enter_context(patch('music_cover.backends.yingmusic_svc.YingMusicSession'))
            session = build.return_value
            session.select.return_value = {
                'checkpoint': {'sha256': cfg['hashes']['model']},
                'adapter': {'sha256': digest(adapter)},
            }
            engines = load_engines(cfg, stack)
            session.select.assert_called_once_with(adapter)

            def convert(mono, native):
                signal, rate = sf.read(mono)
                self.assertEqual((signal.shape, rate), ((RATE,), RATE))
                np.testing.assert_allclose(signal, 0.3, atol=1e-6)
                sf.write(native, np.full(RATE + delta, 0.1), RATE, subtype='FLOAT')
                return dict(
                    cfg['settings'],
                    reference_sha256=digest(self.ref),
                    inference_seconds=0.2,
                    mode='lora',
                    step=300,
                )

            session.convert.side_effect = convert
            for delta in (-1024, 1024, -1025, 1025):
                work = self.root / str(delta)
                work.mkdir()
                (work / 'final.mp3').write_bytes(b'mix')
                report = work / 'report.json'
                job = {
                    'src': str(source),
                    'source': digest(source),
                    'pitch': {'applied_semitones': 0},
                    'dest': str(work / 'song.mp3'),
                    'report': str(report),
                }
                mix = {
                    'warnings': [],
                    'alignment': {'applied_shift_samples': 0, 'status': 'ok'},
                    'vocal_gain': 1.0,
                }
                with (
                    patch('batch_lm.convert.prepare_stems', return_value=(RATE, {'total': source})),
                    patch('batch_lm.convert.mix_routed', return_value=mix),
                    patch('batch_lm.convert.validate', return_value={'peak': 0.7}),
                ):
                    if abs(delta) > 1024:
                        with self.assertRaisesRegex(ValueError, 'output'):
                            render(engines, cfg, job, work, work)
                        continue
                    render(engines, cfg, job, work, work)
                part = json.loads(report.read_text())['converted']['total']
                self.assertEqual(part['native']['step'], 300)
                self.assertEqual(part['tail_adjustment_frames'], -delta)
                saved = self.root / 'audit/yingmusic_svc/joint/total' / (job['source'] + '.wav')
                self.assertEqual(part['converted_sha256'], digest(saved))
                samples, rate = sf.read(saved)
                self.assertEqual((samples.shape, rate), ((RATE,), RATE))
                self.assertAlmostEqual(samples[0], 0.1)
                self.assertAlmostEqual(samples[-1], 0 if delta < 0 else 0.1)
            build.assert_called_once()
            session.select.assert_called_once_with(adapter)

    def test_ssh_keeps_server_paths(self):
        argv = [
            'batch_remote.py',
            '--host',
            'gpu',
            '--repo',
            '/srv/LM',
            '--remote_dir',
            '/srv/batch',
            '--input_dir',
            str(self.root / 'input'),
            '--output_dir',
            str(self.root / 'out'),
            '--backend',
            'yingmusic_svc',
            '--yingmusic-reference',
            'data/样本 1.wav',
            '--yingmusic-adapter',
            '/srv/lora/adapter.pt',
        ]
        with patch('sys.argv', argv), patch('batch_remote.subprocess.run') as remote:
            remote.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                batch_remote.main()
        command = shlex.split(remote.call_args.args[0][-1])
        for flag in ('--yingmusic-reference', '--yingmusic-adapter'):
            self.assertEqual(command[command.index(flag) + 1], argv[argv.index(flag) + 1])
