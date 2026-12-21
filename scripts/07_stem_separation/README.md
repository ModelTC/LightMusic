# 07 · Prepare review stems

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Use the final mix, post-gain vocal and instrumental tracks, and `mix.json` from 06 to create synchronized review stems. `--review` enables stages 07–09.

```bash
bash scripts/07_stem_separation/run.sh --run runs/my_cover --review
```

Open `stems.json` and audition the WAV files under `audio/`. To reconstruct the mix, sum only the ten tracks listed in `leaf_sum_roles`. Adding all twelve tracks duplicates parent stems. Joint conversion puts combined vocals on the lead track and leaves the backing track silent.
