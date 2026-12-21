# Archived so-vits-svc experiments

**English** · [简体中文](README_CN.md) · [Train a new voice](../../../../docs/training.md) · [Convert a song](../../../../docs/backends.md)

These scripts target a fixed dataset and fixed runs in [core.py](core.py). A clean checkout lacks the frozen song cases, audio and experiment checkpoints. Some upstream runs and comparison files were retired. For a new singer, use the training guide linked above.

For an existing experiment, start in the repository root. Verify the [locked experimental assets](../../../../configs/so_vits_svc_experiments_assets.lock.json) with the command below. Add `--download` to fetch missing files. The extra dependencies are listed in [requirements-svc-experiments.txt](../../../../configs/requirements-svc-experiments.txt).

```bash
source scripts/environment.sh
envs/base/bin/python scripts/05_voice_conversion/so_vits_svc/experiments/assets.py
```

- `train.py` compares encoders and learning rates. Use `--resume` only with unchanged code, data and config. `--warmstart` starts a separate experiment with fresh optimizer state.
- `sweep.py` reads frozen requests. Use a new output directory for different inputs or settings. `evaluate.py` caches each split separately. Freeze the choice with `select_model.py` before evaluating the test split.
- `export_selected.py` targets a fixed version. Keep any existing export intact. `mix_delivery.py` reuses the original arrangement and accompaniment. Only compare complete runs with matching case lists.
