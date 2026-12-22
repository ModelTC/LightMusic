"""Routing, reference-window, asset-integrity and pre-mix duration contracts."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import soundfile as sf
from music_cover import yingmusic
from music_cover.audio import sha256
from music_cover.common import resources
from music_cover.modules import voice_conversion
from music_cover.voice import merge_voice_config


class YingMusicContracts(unittest.TestCase):
    def test_official_steps_do_not_inherit_seed_vc_preset(self):
        for steps in (30, 60, 100):
            p = voice_conversion.params({'steps': steps, 'seed': 42}, {'backend': 'yingmusic_svc'})
            self.assertEqual(p['steps'], 100)
            self.assertEqual((p['semitones'], p['auto_f0'], p['candidate_count']), (0, False, 1))
        self.assertEqual(voice_conversion.params({'steps': 30, 'seed': 42}, {})['steps'], 30)

    def test_reject_incomplete_lora_and_incompatible_settings(self):
        for override in ({'mode': 'lora'}, {'mode': 'finetuned'}, {'svc': {'pitch': 2}}, {'reference_policy': 'profile'}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                voice_conversion.params({'steps': 30, 'seed': 42}, {'backend': 'yingmusic_svc', **override})
        c = merge_voice_config({'backend': 'rvc', 'rvc': {'pitch': 3}, 'voice_profile': 'old'}, {'backend': 'yingmusic_svc'})
        self.assertEqual(c['rvc'], {})
        self.assertIsNone(c['voice_profile'])

    def test_lora_routes_through_yingmusic_with_task_reference(self):
        request = dict(steps=30, seed=0, vocal_mode='both', both_strategy='joint')
        config = dict(backend='yingmusic_svc', mode='lora', voice_profile='adapter.pt')
        seed_voice = dict(backend='seed_vc', mode='lora', reference_policy='profile')
        switched = merge_voice_config(seed_voice, config)
        self.assertEqual(switched['reference_policy'], 'task')
        params = voice_conversion.params(request, switched)
        self.assertEqual(voice_conversion.backends(request, config), ['yingmusic_svc'])
        self.assertEqual((params['steps'], params['candidate_seeds']), (100, [0]))
        with tempfile.TemporaryDirectory() as folder, patch.object(voice_conversion, 'decode'):
            root = Path(folder)
            for name in (yingmusic.CHECKPOINT, yingmusic.CONFIG, 'adapter.pt'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            calls = []
            ctx = SimpleNamespace(root=root, request=request, config={voice_conversion.ID: config},
                                  output=lambda stage, key: root / key, execute=lambda *args: calls.append(args))
            inputs = voice_conversion.inputs(ctx)
            self.assertEqual(inputs['reference'], root / 'reference')
            self.assertEqual(inputs['profile'], root.resolve() / 'adapter.pt')
            result = voice_conversion.run(ctx, root, inputs, params)
            call, = calls
            self.assertEqual(call[1], 'convert_yingmusic')
            self.assertEqual(call[call.index('--voice-profile') + 1], inputs['profile'])
            self.assertEqual(call[call.index('--voice-mode') + 1], 'lora')
            self.assertNotIn('candidate_report', result)
            with self.assertRaises(FileNotFoundError):
                yingmusic.resolve_voice('lora', 'missing.pt', root)
        with self.assertRaisesRegex(ValueError, 'Seed-VC'):
            voice_conversion.params(request, dict(config, reference_policy='profile'))
        with self.assertRaisesRegex(ValueError, 'zero_shot'):
            voice_conversion.backends(dict(request, device='mps'), config)
        with self.assertRaisesRegex(ValueError, 'voice-mode lora'):
            merge_voice_config(dict(config, mode='zero_shot'), {'voice_profile': 'adapter.pt'})

    def test_existing_base_interpreter_and_isolated_operation(self):
        root = Path('/project')
        self.assertEqual(resources.python_for(root, 'yingmusic_svc'), root / 'envs/base/bin/python')
        self.assertEqual(resources.execution_python(root, 'unused', 'convert_yingmusic'), root / 'envs/base/bin/python')
        ctx = SimpleNamespace(execute=lambda *args: self.calls.append(args))
        self.calls = []
        with tempfile.TemporaryDirectory() as folder, patch.object(voice_conversion, 'decode'):
            out = Path(folder)
            p = voice_conversion.params({'steps': 30, 'seed': 42}, {'backend': 'yingmusic_svc'})
            result = voice_conversion.run(ctx, out, {'vocals': 'v.wav', 'reference': 'r.wav'}, p)
            call = self.calls[0]
            self.assertEqual(call[1], 'convert_yingmusic')
            self.assertEqual(call[call.index('--steps') + 1], 100)
            self.assertEqual(result, {'converted': out / 'converted.wav', 'conversion': out / 'conversion.json'})

    def test_missing_and_changed_asset_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            asset = root / 'model'; asset.write_bytes(b'official')
            item = {'path': 'model', 'bytes': asset.stat().st_size, 'sha256': sha256(asset)}
            (root / yingmusic.LOCK).write_text(json.dumps({'assets': [item], 'source': {'files': []}}))
            yingmusic.check_assets(root)
            asset.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                yingmusic.check_assets(root)
            asset.unlink()
            with self.assertRaises(FileNotFoundError):
                yingmusic.check_assets(root)

    def test_reference_is_not_silently_truncated_and_tail_not_padded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, reference, converted = (root / x for x in ('source.wav', 'reference.wav', 'converted.wav'))
            tone = (0.1 * np.sin(np.arange(44100 * 26) * 2 * np.pi * 220 / 44100)).astype(np.float32)
            sf.write(source, tone[:44100 * 3], 44100, subtype='FLOAT')
            sf.write(reference, tone[:44100 * 25], 44100, subtype='FLOAT')
            info, ref = yingmusic.validate_audio(source, reference)
            self.assertEqual(ref['duration_s'], 25)
            sf.write(converted, tone[:44100 * 3 - 400], 44100)
            yingmusic.validate_output(info, converted)
            sf.write(converted, tone[:44100 * 2], 44100)
            with self.assertRaisesRegex(ValueError, 'duration mismatch'):
                yingmusic.validate_output(info, converted)
            sf.write(reference, tone[:44100 * 25 + 1], 44100)
            with self.assertRaisesRegex(ValueError, 'exceeds 25'):
                yingmusic.validate_audio(source, reference)
            sf.write(reference, np.zeros(44100), 44100)
            with self.assertRaisesRegex(ValueError, 'audible'):
                yingmusic.validate_audio(source, reference)

    def test_official_f0_preprocessor_obeys_explicit_zero(self):
        # Exercise the pinned upstream pitch function, not a reimplementation.
        import importlib.util
        try:
            import torch
        except ImportError:
            self.skipTest('Torch is required for this native CPU contract')
        path = Path(__file__).resolve().parents[1] / 'third_party/YingMusic-SVC/mm4.py'
        if not path.exists():
            self.skipTest('Initialize the YingMusic-SVC submodule for the native test')
        spec = importlib.util.spec_from_file_location('yingmusic_pitch_contract', path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict('os.environ'):
            spec.loader.exec_module(module)
        original = torch.tensor([[0., 110., 220.]])
        adjusted, shift = module.preprocess_voice_conversion(torch.tensor([440.]), torch.tensor([110.]),
                                                            original, forch_pitch_shift=0)
        self.assertEqual(shift, 0)
        self.assertTrue(torch.equal(adjusted, original))


if __name__ == '__main__':
    unittest.main()
