import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import soundfile as sf
from music_cover import vevo2
from music_cover.audio import sha256
from music_cover.common import resources
from music_cover.modules import voice_conversion


class Vevo2Contracts(unittest.TestCase):
    def test_route_uses_base_native_rate_and_official_steps(self):
        for steps in (30, 60, 100):
            p = voice_conversion.params({'steps': steps, 'seed': 42}, {'backend': 'vevo2'})
            self.assertEqual((p['steps'], p['semitones'], p['auto_f0'], p['candidate_count']), (32, 0, False, 1))
        self.assertEqual(resources.execution_python('/project', 'unused', 'convert_vevo2'), Path('/project/envs/base/bin/python'))
        calls = []; ctx = SimpleNamespace(execute=lambda *a: calls.append(a))
        with tempfile.TemporaryDirectory() as folder, patch.object(voice_conversion, 'decode') as decoder:
            result = voice_conversion.run(ctx, Path(folder), {'vocals':'v.wav','reference':'r.wav'}, p)
            self.assertEqual(decoder.call_args.kwargs['rate'], 24000)
            self.assertEqual(calls[0][1], 'convert_vevo2')
            self.assertEqual(result['converted'].name, 'converted.wav')

    def test_training_modes_rejected(self):
        for mode in ('finetuned', 'lora'):
            with self.assertRaises(ValueError):
                voice_conversion.params({'steps':30,'seed':42}, {'backend':'vevo2','mode':mode})

    def test_asset_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'configs').mkdir(); p=root/'model';p.write_bytes(b'official')
            item={'path':'model','bytes':p.stat().st_size,'sha256':sha256(p)}
            (root/vevo2.LOCK).write_text(json.dumps({'assets':[item],'source':{'files':[]}}))
            vevo2.check_assets(root); p.write_bytes(b'corrupt!')
            with self.assertRaises(ValueError): vevo2.check_assets(root)

    def test_reference_and_output_not_silently_truncated(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source,ref,out=[root/n for n in ('source.wav','reference.wav','converted.wav')]
            y=(.1*np.sin(np.arange(26*24000)*2*np.pi*220/24000)).astype('float32')
            sf.write(source,y[:24000*3],24000);sf.write(ref,y[:24000*25],24000)
            info,_=vevo2.validate_audio(source,ref)
            sf.write(out,y[:24000*3],24000);vevo2.validate_output(info,out)
            sf.write(out,y[:24000*3-480],24000)
            with self.assertRaises(ValueError):vevo2.validate_output(info,out)
            sf.write(ref,y[:24000*25+1],24000)
            with self.assertRaises(ValueError):vevo2.validate_audio(source,ref)

    def test_windows_cover_every_sample_without_whisper_truncation(self):
        for samples in (24000, 24*24000, 24*24000+1, 30*24000, 299*24000+7, 601*24000+1):
            plan=vevo2.chunk_plan(samples)
            self.assertEqual(plan[0][0],0)
            self.assertLess(plan[-1][1]-samples,vevo2.TOKEN_HOP)
            sums=np.zeros(plan[-1][1]); reconstructed=np.zeros_like(sums)
            original=np.sin(np.arange(len(sums))*.013)
            for i,(a,b) in enumerate(plan):
                self.assertEqual(a%vevo2.TOKEN_HOP,0)
                self.assertEqual(b%vevo2.TOKEN_HOP,0)
                self.assertLessEqual(b-a,30*24000)
                w=vevo2.overlap_weights(plan,i)
                self.assertTrue(np.all(w>=0))
                sums[a:b]+=w; reconstructed[a:b]+=w*original[a:b]
            self.assertTrue(np.all(sums>0))
            np.testing.assert_allclose((reconstructed/sums)[:samples],original[:samples],atol=1e-14)


if __name__ == '__main__': unittest.main()
