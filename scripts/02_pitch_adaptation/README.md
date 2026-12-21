# 02 · Choose the song key

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Read the melody from 01. With `auto` or a nonzero shift, separate the source vocals and use RMVPE to compare their pitch with the range reference. Set `modules.02_pitch_adaptation.reference_kind` to `singing` for sung material.

```bash
bash scripts/02_pitch_adaptation/run.sh --run runs/my_cover --transpose auto
```

`--transpose 0` copies the score without pitch analysis. A fixed integer from −12 to +12 sets the shift. `auto` searches −6 to +6 by default. It can keep the key for speech or weak evidence. For longer sung references, set `range_references` to a list of files in this module.

Read `applied_semitones` in `transposition.json`. Stage 03 uses `score_transposed.abc` for generation. In the original workflow, 04 uses the plan to shift audio instead.
