"""Sampling, CLI and restart invariants independent of CUDA and submodules."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from music_cover.yingmusic_training.config import parse
from music_cover.yingmusic_training.sampling import batches
from music_cover.yingmusic_training.trainer import resume_contract, truncate_metrics


class TrainingContracts(unittest.TestCase):
    def setUp(self):
        self.argv = ['--dataset', 'features', '--output', 'run']
        _, self.cfg = parse(self.argv + ['--batch-size', '2', '--accumulation', '2', '--steps', '5'])

    def test_restart_and_distributed_order_across_epochs(self):
        single = replace(self.cfg, batch_size=4)
        expected = list(batches(9, single, 0, 0, 1))
        left = list(batches(9, self.cfg, 0, 0, 2))
        right = list(batches(9, self.cfg, 0, 1, 2))
        self.assertEqual(expected, [x + y for x, y in zip(left, right)])
        self.assertEqual(right[4:], list(batches(9, self.cfg, 2, 1, 2)))
        self.assertGreater(expected[-1][-1][0], 1)
        for epoch in range(4):
            self.assertCountEqual([i for batch in expected for e, i in batch if e == epoch], range(9))

    def test_resume_contract(self):
        def contract(cfg=self.cfg, dataset='same', world=1):
            return resume_contract(cfg, SimpleNamespace(fingerprint=dataset), world, 'base')

        self.assertEqual(contract(), contract(replace(self.cfg, steps=6, save_every=3, workers=1)))
        self.assertNotEqual(contract(), contract(dataset='new'))
        self.assertNotEqual(contract(), contract(world=2))
        for change in ({'seed': 17}, {'rank': 4}, {'batch_size': 1}):
            self.assertNotEqual(contract(), contract(replace(self.cfg, **change)))

    def test_resume_discards_partial_updates_after_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.jsonl'
            saved = '{"step": 1}\n{"step": 2}\n'
            path.write_text(saved + '{"step": 3}\n{"ste')
            truncate_metrics(path, 2)
            self.assertEqual(path.read_text(), saved)

    def test_config_template_and_overrides(self):
        _, cfg = parse(self.argv + ['--warmup', '0', '--seed', '0', '--weight-decay', '0'])
        self.assertEqual(cfg.rank, 8)
        self.assertEqual(cfg.batch_size * cfg.accumulation, 16)
        self.assertEqual((cfg.warmup, cfg.seed, cfg.weight_decay), (0, 0, 0.0))

    def test_reject_bad_values(self):
        for change in (
            {'precision': 'bad'},
            {'learning_rate': float('nan')},
            {'batch_size': 0},
            {'accumulation': False},
            {'seed': -1},
            {'rank': 0},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.cfg, **change)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(['--dataset', 'features', '--output', 'features/00_manifest'])
