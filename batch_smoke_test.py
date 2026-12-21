"""Fast local checks. No GPU, input music or model weights required."""
import json
import tempfile
import unittest
from pathlib import Path

from batch_lm.separate import REVISION, cached, digest, publish
from batch_voice_convert import companion, discover, verified_report


class BatchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_filenames(self):
        sub = self.root/'子目录'
        sub.mkdir()
        song = sub/'A & B.FLAC'
        song.touch()
        (sub/'后缀.txt').touch()
        out = self.root/'out'
        out.mkdir()
        (out/'already.mp3').touch()
        self.assertEqual(discover(self.root,out), [(song,Path('子目录/A & B.mp3'))])
        (sub/'A & B.wav').touch()
        with self.assertRaises(ValueError):
            discover(self.root,out)

    def test_new_directory_resume_and_tampering(self):
        dest = self.root/'out.mp3'
        dest.write_bytes(b'data')
        report = self.root/'.lm'/'out.mp3.json'
        job = dict(report=str(report),dest=str(dest),signature='v1')
        self.assertFalse(verified_report(job))
        publish(report,dict(status='ok',signature='v1',mp3_sha256=digest(dest)))
        self.assertTrue(verified_report(job))
        self.assertFalse(verified_report(dict(job,signature='v2')))
        dest.write_bytes(b'bad')
        self.assertFalse(verified_report(job))

    def test_cache_invalidated(self):
        p = self.root/'src.total.wav'
        p.write_bytes(b'1')
        lead = self.root/'src.lead.wav'
        lead.write_bytes(b'lead')
        publish(self.root/'src.json', dict(source='src',solo=False,
                hashes={'total':digest(p),'lead':digest(lead)},revision=REVISION))
        self.assertTrue(cached(self.root,'src'))
        self.assertFalse(cached(self.root,'src',True))
        p.write_bytes(b'2')
        self.assertFalse(cached(self.root,'src'))

    def test_companions(self):
        model = self.root/'checkpoints/G_12000.pth'
        c = self.root/'model_config.json'
        c.write_text(json.dumps({}))
        self.assertEqual(companion(model,None,[c.name]),c)
        with self.assertRaises(FileNotFoundError):
            companion(model,None,['added.index'])


if __name__ == '__main__':
    unittest.main()
