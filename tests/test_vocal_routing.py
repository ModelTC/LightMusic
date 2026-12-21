"""Cross-stage routing on a fixed timeline, without GPU dependencies."""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from music_cover.modules import mix, vocal_separation as split, voice_conversion as vc
from music_cover.pipeline import DEFAULT_REQUEST
from music_cover.vocal_routing import route_for


class RoutingTests(unittest.TestCase):
    def test_legacy_new_and_invalid_requests(self):
        self.assertEqual(route_for({}), 'lead')
        self.assertEqual(route_for(DEFAULT_REQUEST), 'joint')
        self.assertEqual(split.backends(DEFAULT_REQUEST, {}), ['separator'])
        for request in [dict(vocal_mode='both', backing_reference='x'),
                        dict(vocal_mode='lead', backing_voice_profile='x'),
                        dict(vocal_mode='all'), dict(both_strategy='parallel')]:
            with self.assertRaises(ValueError):
                route_for(request)
        with self.assertRaisesRegex(ValueError, 'Zero-shot'):
            vc.params(dict(DEFAULT_REQUEST, both_strategy='separate', backing_voice_profile='x'), {})

    def test_device_and_voice_plans_use_the_same_routing(self):
        from music_cover import pipeline
        for device, budget in (('cuda', 64), ('mps', 16)):
            argv = ['pipeline', '--config', 'configs/examples/cover.yaml', '--plan',
                    '--device', device, '--both-strategy', 'separate', '--backing-reference', 'data/harmony.wav']
            with self.subTest(device=device), patch('sys.argv', argv), patch('sys.stdout', new_callable=io.StringIO) as out:
                pipeline.main()
                plan = json.loads(out.getvalue())
                self.assertEqual(plan['route'], 'separate')
                self.assertEqual(plan['backing_reference'], 'data/harmony.wav')
                self.assertEqual(plan['transpose'], 'auto')
                self.assertEqual(plan['modules']['03_style_generation']['config']['memory_budget_gib'], budget)
                self.assertIn('lead_duo', plan['modules'][split.ID]['backends'])

    def test_mac_rejects_trained_duet_before_resolving_profiles(self):
        from music_cover import pipeline
        argv = ['pipeline', '--plan', '--device', 'mps', '--voice-backend', 'rvc',
                '--voice-mode', 'finetuned', '--voice-profile', 'lead.json',
                '--both-strategy', 'separate', '--backing-voice-profile', 'harmony.json']
        with patch('sys.argv', argv), patch('sys.stderr', new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as exit_code:
                pipeline.main()
            self.assertEqual(exit_code.exception.code, 2)
            self.assertIn('zero_shot', err.getvalue())

    def test_profile_files_tracked_separately(self):
        for mode in ('backing', 'both'):
            request = dict(DEFAULT_REQUEST, vocal_mode=mode, both_strategy='separate',
                           backing_voice_profile='harmony.json')
            config = dict(mode='finetuned', backend='rvc', voice_profile='main.json')
            ctx = SimpleNamespace(request=request, root=Path('.'), output=lambda stage, role:role,
                                  config={vc.ID:config})
            def voice(mode, profile, root, backend):
                return dict(checkpoint=profile+'.pth', config='params', profile=profile,
                            index=profile+'.index')
            with patch.object(vc, 'resolve_voice', side_effect=voice):
                inputs = vc.inputs(ctx)
            prefix = 'secondary/' if mode == 'both' else ''
            self.assertEqual(inputs[prefix+'profile'], 'harmony.json')
            self.assertEqual(inputs[prefix+'index'], 'harmony.json.index')
            self.assertEqual(inputs[prefix+'vocals'], 'backing')
            if prefix:
                self.assertEqual(inputs['profile'], 'main.json')

    def test_real_mix_for_both_arrangements(self):
        for arrangement in ('original', 'generated'):
            for mode, strategy in [('both','joint'), ('both','separate'), ('lead','joint'), ('backing','joint')]:
                with self.subTest(arrangement=arrangement, mode=mode, strategy=strategy):
                    self.render(arrangement, mode, strategy)

    def render(self, arrangement, mode, strategy):
        request = dict(DEFAULT_REQUEST, arrangement=arrangement, vocal_mode=mode, both_strategy=strategy)
        route = route_for(request)
        separate = route in ('backing', 'separate')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def wave(name, data):
                sf.write(root / name, data, 48000, subtype='FLOAT')
                return root / name
            t = np.arange(96000) / 48000.
            def tone(f):
                x = .08 * np.sin(2*np.pi*f*t) * (1+.25*np.sin(3*np.pi*t))
                return np.column_stack([x, x])
            lead, backing, inst = tone(230), tone(390), tone(100)
            cover = wave('in.wav', lead+backing+inst)
            reference = wave('ref.wav', lead)
            if separate:
                request['backing_reference'] = wave('ref2.wav', backing)
            jobs = []
            def execute(env, operation, out, *args):
                jobs.append(operation)
                if operation == 'separate':
                    wave(out/'vocals.wav', lead+backing)
                    wave(out/'instrumental.wav', inst)
                elif operation == 'lead':
                    wave(out/'lead.wav', lead)
                    wave(out/'backing.wav', backing)
                elif operation == 'convert':
                    is_back = route=='backing' or out.name=='secondary'
                    ref = Path(args[args.index('--reference')+1])
                    self.assertEqual(ref.name, 'backing_reference.wav' if is_back else 'ref.wav')
                    wave(out/'converted.wav', tone(540 if is_back else 310)[:,0])
                    (out/'conversion.json').write_text('{}')
                else:
                    self.fail(operation)
            resolved = {'00_prepare': {'reference':reference, 'source':cover},
                        '03_style_generation': {'cover':cover}}
            ctx = SimpleNamespace(root=root, request=request, config={vc.ID:vc.DEFAULTS},
                                  resolved=resolved, execute=execute,
                                  output=lambda stage, role:resolved[stage][role])
            s, c, m = [root / v for v in ('04','05','06')]
            for path in (s,c,m):path.mkdir()
            files = dict(cover=cover)
            if arrangement == 'original':
                plan = root/'plan.json'
                plan.write_text('{"applied_semitones":0}')
                files['plan'] = plan
            with patch.object(split, 'decode', side_effect=shutil.copyfile):
                resolved[split.ID] = split.run(ctx, s, files, split.params(request, {}))
            self.assertEqual('lead' in jobs, route!='joint')
            with patch.object(vc,'resolve_voice',return_value={'checkpoint':'fake','config':'fake'}):
                resolved[vc.ID] = vc.run(ctx, c, vc.inputs(ctx), vc.params(request, {}))
            self.assertEqual(jobs.count('convert'), 2 if route=='separate' else 1)
            out = mix.run(ctx, m, mix.inputs(ctx), mix.params(request, mix.DEFAULTS))
            self.assertEqual(json.loads(out['metrics'].read_text())['route'], route)
            def audio(role):return sf.read(out[role])[0]
            self.assertLess(abs(audio('residual')).max(), 1e-6)
            self.assertEqual(sf.info(out['final']).frames, len(t))
            if route=='joint':
                self.assertFalse(audio('backing_post_gain').any())
            elif route=='backing':
                np.testing.assert_allclose(audio('vocal_post_gain'),lead,atol=1e-6)
            elif route=='lead':
                np.testing.assert_allclose(audio('backing_post_gain'),backing,atol=1e-6)
            if separate:
                self.assertEqual(np.argmax(abs(np.fft.rfft(audio('backing_post_gain')[:,0]))),1080)
            if route!='backing':
                self.assertEqual(np.argmax(abs(np.fft.rfft(audio('vocal_post_gain')[:,0]))),620)
