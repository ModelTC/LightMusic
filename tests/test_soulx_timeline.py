"""Exercise upstream segmentation/assembly without weights or a GPU."""
import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest


class SoulXTimeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import numpy as np
        except ImportError:
            raise unittest.SkipTest('Torch needed for upstream timeline tests')
        source = Path(__file__).resolve().parents[1] / 'third_party/SoulX-Singer/soulxsinger/models/soulxsinger_svc.py'
        if not source.is_file(): raise unittest.SkipTest('Initialize SoulX submodule')
        tree = ast.parse(source.read_text())
        original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SoulXSingerSVC')
        methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in ('infer', 'build_vocal_segments')]
        cls_node = ast.ClassDef(name='Timeline', bases=[], keywords=[], body=methods, decorator_list=[])
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), cls_node], type_ignores=[])
        ns = {'torch': torch, 'np': np, '_autocast_if': lambda enabled: nullcontext(),
              'tqdm': lambda iterable, **kwargs: iterable}
        exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), ns)
        cls.Model = ns['Timeline']; cls.torch = torch

    def run_timeline(self, seconds, silent_tail=0):
        t = self.torch; frames = round(seconds * 24000)
        model = self.Model(); model.audio_cfg = SimpleNamespace(sample_rate=24000, hop_size=480)
        model.mel = lambda wave: t.zeros(1, 50, 128)
        model.infer_segment = lambda **kwargs: kwargs['gt_wav'].squeeze(0).clone()
        wave = t.ones(1, frames)
        f0 = t.full((1, (frames + 479) // 480), 220.)
        if silent_tail:
            wave[:, -silent_tail * 24000:] = 0
            f0[:, -silent_tail * 50:] = 0
        output, shift = model.infer(t.ones(1, 24000), wave, t.full((1, 50), 220.), f0)
        self.assertEqual(output.numel(), frames)
        self.assertEqual(shift, 0)
        return wave.flatten(), output.flatten()

    def test_context_boundary_and_long_timeline_preserved(self):
        for seconds in (29.98, 30., 31., 301.02):
            with self.subTest(seconds=seconds):
                source, output = self.run_timeline(seconds)
                self.torch.testing.assert_close(source, output)

    def test_upstream_short_interval_merge_is_bounded(self):
        from music_cover.soulx import bound_segments
        f0=self.torch.full((1,3000),220.)
        f0[:,700:720]=0
        model=self.Model()
        overlaps,writes=model.build_vocal_segments(f0,uv_frames_th=10,min_duration_sec=15.,max_duration_sec=30.)
        self.assertTrue(any(b-a>30 for a,b in overlaps))
        safe,selected,changes=bound_segments(overlaps,writes)
        self.assertTrue(changes)
        self.assertTrue(all(round((b-a)*50)<=1500 for a,b in safe))
        self.assertEqual(sum(round((b-a)*50) for a,b in writes),sum(round((b-a)*50) for a,b in selected))

    def test_silent_tail_retains_full_duration(self):
        source, output = self.run_timeline(320, silent_tail=20)
        self.torch.testing.assert_close(source, output)

    def test_official_filter_can_omit_tiny_voiced_tail(self):
        source, output = self.run_timeline(30.02)
        # Official >=10 voiced-frame filter drops this one-frame final segment.
        # The integration must record omitted_voiced_frames, never claim full coverage.
        self.torch.testing.assert_close(source[:-480], output[:-480])
        self.assertTrue(bool((output[-480:] == 0).all()))


if __name__ == '__main__': unittest.main()
