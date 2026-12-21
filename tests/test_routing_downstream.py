"""07–11 must follow the stems and references actually routed through 05/06."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from music_cover.audio import export_mp3, inspect_audio
from music_cover.common.io import write_json
from music_cover.common.validation import verify_delivery
from music_cover.modules import evaluation, stem_separation


class DownstreamRoutingTests(unittest.TestCase):
    def context(self, mode, strategy='joint'):
        return SimpleNamespace(
            request=dict(vocal_mode=mode, both_strategy=strategy, transpose='auto', review=False),
            config={evaluation.ID: dict(evaluation.DEFAULTS, voice_check=True)},
            resolved={'05_voice_conversion': {'backing_reference': 'other.wav'}, '06_mix': {}},
            output=lambda stage, key: key,
        )

    def test_review_uses_rendered_post_gain_stems(self):
        result = stem_separation.inputs(self.context('backing'))
        for role in ('vocal', 'backing', 'instrumental'):
            self.assertIn(role + '_post_gain', result)
        self.assertNotIn('aligned_vocal', result.values())

    def test_diagnostics_follow_the_converted_part(self):
        result = evaluation.inputs(self.context('backing'))
        self.assertEqual(result['voice_source'], 'backing')
        self.assertEqual(result['voice_reference'], 'other.wav')
        self.assertEqual(result['backing_after'], 'aligned_vocal')
        self.assertEqual(result['after'], 'vocal_post_gain')
        result = evaluation.inputs(self.context('both', 'separate'))
        self.assertEqual(result['voice_source'], 'vocals')
        self.assertEqual(result['voice_reference'], 'reference')
        self.assertEqual(result['backing_voice_reference'], 'other.wav')
        self.assertEqual(result['backing_voice_converted'], 'aligned_backing')
        self.assertNotIn('backing_before', evaluation.inputs(self.context('both')))

    def test_delivered_tracks_follow_all_four_routes_and_detect_tampering(self):
        for route in ('joint', 'lead', 'backing', 'separate'):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                def wav(name, wave):
                    path = root / name
                    sf.write(path, wave, 48000, format='WAV', subtype='FLOAT')
                    return inspect_audio(path)

                mono = np.linspace(-.04, .04, 4800, dtype=np.float32)
                converted = np.stack([mono, mono], axis=1)
                stereo = np.stack([mono, -mono], axis=1)
                zeros = np.zeros_like(stereo)
                lead = stereo if route == 'backing' else converted
                backing = dict(joint=zeros, lead=stereo, backing=converted, separate=-converted)[route]
                wav('vocals_after.wav', mono)
                wav('lead.wav', stereo)
                wav('backing.wav', stereo)
                wav('backing_after.wav', -mono)
                wav('instrumental.wav', stereo)
                wav('instrumental_post_gain.wav', stereo)
                wav('vocal_post_gain.wav', lead)
                wav('backing_post_gain.wav', backing)
                wav('mix_residual.wav', zeros)
                final = lead + backing + stereo
                master = dict(wav('final.wav', final), master_gain=1.)
                write_json(root / 'checks.json', dict(route=route, vocal_gain=1., final=master,
                                                       final_mp3=export_mp3(root / 'final.wav', root / 'final.mp3')))
                self.assertTrue(verify_delivery(root, review=False)['post_gain_roles_verified'])
                wav('backing_post_gain.wav', backing + .1)
                with self.assertRaisesRegex(ValueError, 'backing differs'):
                    verify_delivery(root, review=False)
