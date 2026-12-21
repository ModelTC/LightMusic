# 03 · Generate a new arrangement

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

For `--arrangement generated`, YuE2 combines the lyrics from 00, `score_transposed.abc` from 02 and a style prompt. For `original`, skip directly to [04](../04_vocal_separation/README.md).

```bash
bash scripts/03_style_generation/run.sh --run runs/my_cover --style "Upbeat R&B, Rhodes piano, layered vocal harmonies" --seed 42
```

Listen to `generated/audio.flac` for missing sections and backing vocals. This file sets the new timeline. The target voice is applied in 05. `--memory-budget-gib` overrides the generation budget. The default is 64 GiB on CUDA and 16 GiB on MPS.
