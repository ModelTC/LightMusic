import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import soundfile as sf
from music_cover import soulx
from music_cover.audio import sha256
from music_cover.common import resources
from music_cover.modules import voice_conversion


class SoulXContracts(unittest.TestCase):
    def test_route_uses_base_native_rate_and_official_steps(self):
        for steps in (30, 60, 100):
            p = voice_conversion.params({'steps': steps, 'seed': 42}, {'backend': 'soulx_singer_svc'})
            self.assertEqual((p['steps'], p['semitones'], p['auto_f0'], p['candidate_count']), (32, 0, False, 1))
        self.assertEqual(resources.execution_python('/project', 'unused', 'convert_soulx'), Path('/project/envs/base/bin/python'))
        calls = []; ctx = SimpleNamespace(execute=lambda *a: calls.append(a))
        with tempfile.TemporaryDirectory() as folder, patch.object(voice_conversion, 'decode') as decoder:
            result = voice_conversion.run(ctx, Path(folder), {'vocals':'v.wav','reference':'r.wav'}, p)
            self.assertEqual(decoder.call_args.kwargs['rate'], 24000)
            self.assertEqual(calls[0][1], 'convert_soulx')
            self.assertEqual(result['converted'].name, 'converted.wav')

    def test_training_modes_rejected(self):
        for mode in ('finetuned', 'lora'):
            with self.assertRaises(ValueError):
                voice_conversion.params({'steps':30,'seed':42}, {'backend':'soulx_singer_svc','mode':mode})

    def test_asset_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'configs').mkdir(); p=root/'model';p.write_bytes(b'official')
            item={'path':'model','bytes':p.stat().st_size,'sha256':sha256(p)}
            (root/soulx.LOCK).write_text(json.dumps({'assets':[item],'source':{'files':[]}}))
            soulx.check_assets(root); p.write_bytes(b'corrupt!')
            with self.assertRaises(ValueError): soulx.check_assets(root)

    def test_reference_and_output_not_silently_truncated(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source,ref,out=[root/n for n in ('source.wav','reference.wav','converted.wav')]
            y=(.1*np.sin(np.arange(26*24000)*2*np.pi*220/24000)).astype('float32')
            sf.write(source,y[:24000*3],24000);sf.write(ref,y[:24000*25],24000)
            info,_=soulx.validate_audio(source,ref)
            sf.write(out,y[:24000*3],24000);soulx.validate_output(info,out)
            sf.write(out,y[:24000*3-480],24000)
            with self.assertRaises(ValueError):soulx.validate_output(info,out)
            sf.write(ref,y[:24000*25+1],24000)
            with self.assertRaises(ValueError):soulx.validate_audio(source,ref)

    def test_f0_requires_full_timeline_beyond_five_minutes(self):
        samples=301*24000+1
        f0=np.full(soulx.f0_frames(samples),220.,np.float32)
        self.assertEqual(soulx.validate_f0(f0,samples)['frames'],15051)
        for invalid in (f0[:15000],np.zeros_like(f0),f0[None,:],np.full_like(f0,np.nan)):
            with self.assertRaises(ValueError):soulx.validate_f0(invalid,samples)

    def test_overlong_segments_preserve_exact_selected_write_coverage(self):
        overlaps=[(0.,42.),(38.,66.),(66.,100.)]
        segments=[(0.,42.),(42.,66.),(76.,100.)]
        safe, writes, changes=soulx.bound_segments(overlaps,segments)
        self.assertEqual([r['pieces'] for r in changes],[2,1])
        self.assertEqual(safe[2],overlaps[1])
        original=np.zeros(5000,dtype=bool); actual=original.copy()
        for a,b in segments:original[round(a*50):round(b*50)]=True
        for (a,b),(start,end) in zip(safe,writes):
            self.assertLessEqual(round((b-a)*50),1500)
            self.assertLessEqual(a,start);self.assertEqual(b,end)
            actual[round(start*50):round(end*50)]=True
        np.testing.assert_array_equal(original,actual)


if __name__ == '__main__': unittest.main()
