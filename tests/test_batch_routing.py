"""Pure-cover CLI and routing regression tests. No weights or GPU required."""
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from batch_lm.autopitch import recommend, run
from batch_lm.convert import load_engines, prepare_stems
from batch_lm.separate import RATE, REVISION, digest, publish
from batch_voice_convert import parse, voice_config, workflow


def arguments(*argv):
    with patch('sys.argv', ['batch_voice_convert.py', *argv]):
        return parse()


class BatchRoutingTest(unittest.TestCase):
    def test_config_priority(self):
        with tempfile.TemporaryDirectory() as folder, patch('batch_voice_convert.ROOT', Path(folder)):
            base = Path(folder) / 'configs'
            self.assertEqual(arguments().defaults, base / 'batch_voice.json')
            private = base / 'local/batch.json'
            private.parent.mkdir(parents=True)
            private.write_text('{}')
            self.assertEqual(arguments().defaults, private)
            self.assertEqual(arguments('--defaults', 'custom.json').defaults, Path('custom.json'))

    def test_switches(self):
        for flags, route in [
            ([], 'joint'), (['--solo'], 'joint'),
            (['--vocal-mode', 'lead'], 'lead'),
            (['--vocal-mode', 'backing'], 'backing'),
            (['--vocal-mode', 'both', '--both-strategy', 'separate'], 'separate'),
        ]:
            args = arguments(*flags)
            selected, plan = workflow(args, {}, 'rvc')
            self.assertEqual((selected, plan['applied_semitones']), (route, 0))
            self.assertEqual(args.solo, route == 'joint')
        self.assertEqual(workflow(arguments('--transpose', '-3'), {}, 'rvc')[1]['applied_semitones'], -3)

    def test_invalid_flags(self):
        for flags in [
            ['--vocal-mode', 'backing', '--solo'],
            ['--vocal-mode', 'lead', '--both-strategy', 'joint'],
            ['--backing-model', 'x'], ['--transpose', '13'],
            ['--range-reference', 'x'], ['--transpose', 'auto'],
            ['--vocal-mode', 'backing', '--model_path', 'main', '--backing-model', 'other'],
        ]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                workflow(arguments(*flags), {}, 'rvc')
        with self.assertRaises(ValueError):
            workflow(arguments('--both-strategy', 'separate', '--backing-model', 'b'), {}, 'both')

    def test_explicit_speech_auto_uses_recommendation_or_zero(self):
        for suggested, expected in [(4, 4), (-6, -6), (None, 0)]:
            plan = recommend(dict(recommended_semitones=suggested, applied_semitones=0,
                                  status='reference_kind_unconfirmed', confidence='low', algorithm='v2'))
            self.assertEqual(plan['applied_semitones'], expected)

    def test_auto_runs_cuda_pitch_on_total_and_applies_speech_recommendation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = root/'ref.wav'
            total = root/'song.total.wav'
            ref.write_bytes(b'reference')
            total.write_bytes(b'total')
            publish(root/'song.json', {'source': 'song', 'solo': True, 'revision': REVISION,
                                      'hashes': {'total': digest(total)}})
            _, pitch = workflow(arguments('--transpose', 'auto'), {'range_reference': str(ref)}, 'rvc')
            request = root/'request.json'
            publish(request, {'pitch': pitch, 'cache': d, 'keys': ['song'], 'wait': 0, 'solo': True})

            def measure(args):
                self.assertEqual(args.device, 'cuda')
                tracks = json.loads(args.request.read_text())['tracks']
                self.assertEqual(tracks, {'reference': str(ref.resolve()), 'song': str(total)})
                for key, shift in [('reference', 4), ('song', 0)]:
                    np.savez(args.output/f'{key}_f0.npz', f0=np.full(1000, 220 * 2**(shift/12)),
                             rms=np.ones(1000), hop_seconds=.01)

            with patch('music_cover.backends.rmvpe.pitch', measure):
                run(request)
            plan = json.loads((root/'plans.json').read_text())['song']
            self.assertEqual(plan['recommended_semitones'], 4)
            self.assertEqual(plan['applied_semitones'], 4)

    def test_backing_has_independent_companions(self):
        args = arguments('--model_path', 'lead.pth', '--index_path', 'lead.index',
                         '--rvc_config', 'lead.json', '--backing-model', 'alt.pth',
                         '--both-strategy', 'separate')
        route, _ = workflow(args, {}, 'rvc')
        with patch('batch_voice_convert.config', side_effect=lambda _, a, d: vars(a)) as load:
            cfg = voice_config('rvc', args, {}, route)
        self.assertEqual(load.call_count, 2)
        self.assertEqual(str(cfg['model_path']), 'lead.pth')
        self.assertEqual(cfg['backing']['model_path'], 'alt.pth')
        for field in ['speaker','index_path','rvc_config']:
            self.assertIsNone(cfg['backing'][field])
        self.assertEqual(str(cfg['index_path']), 'lead.index')

    def test_distinct_speakers_share_svc_runtime(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            model = Path(d)/'G.pth'
            model.touch()
            publish(Path(d)/'config.json', {
                'spk': {'A': 0, 'B': 1},
                'data': {'sampling_rate': 44100, 'hop_length': 512},
                'model': {'speech_encoder': 'vec768l12', 'ssl_dim': 768, 'gin_channels': 768,
                          'vocoder_name': 'nsf-hifigan', 'n_speakers': 2}})
            args = arguments('--model_path', str(model), '--both-strategy', 'separate',
                             '--speaker', 'A', '--backing-speaker', 'B')
            route, _ = workflow(args, {}, 'svc')
            cfg = voice_config('svc', args, {'svc': {'settings': {}}}, route)
            with patch('music_cover.backends.so_vits_svc.runtime') as runtime, \
                    patch('music_cover.backends.so_vits_svc.Converter') as build:
                engines = load_engines(cfg, stack)
            runtime.assert_called_once()
            self.assertEqual([call.args[2] for call in build.call_args_list], ['A', 'B'])
            self.assertEqual(engines['lead'][1]['speaker'], 'A')
            self.assertEqual(engines['backing'][1]['speaker'], 'B')

    def test_prepare_stems_and_shift_all_tracks_once(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root/'song.wav'
            lead = np.ones((RATE, 2), 'float32') * .25
            total = lead * 1.5
            full = total + .1
            sf.write(src, full, RATE, subtype='FLOAT')
            key = digest(src)
            for route in ['joint', 'separate', 'lead', 'backing']:
                work = root/route
                work.mkdir()
                hashes = {}
                for role, data in [('total',total),('lead',lead)]:
                    path = root/f'{key}.{role}.wav'
                    sf.write(path, data, RATE, subtype='FLOAT')
                    hashes[role] = digest(path)
                publish(root/(key+'.json'), dict(source=key, solo=route=='joint',
                        revision=REVISION, hashes=hashes))
                with patch('batch_lm.convert.decode',return_value=full):
                    _, stems = prepare_stems(src,key,root,work,route,0)
                    got = sum(sf.read(f)[0] for f in stems.values())
                    np.testing.assert_allclose(got, full, atol=1e-6)
                    with patch('batch_lm.convert.transpose_track') as move:
                        prepare_stems(src,key,root,work,route,-2)
                    self.assertEqual(move.call_count, len(stems))
                    self.assertTrue(all(call.args[2] == -2 for call in move.call_args_list))


if __name__ == '__main__':
    unittest.main()
