# 10 · Check the mix and diagnostics

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Compare the source and final audio with the mix record. With review enabled, 07–09 must have succeeded. Use `--no-review` to evaluate the mix without those stages.

```bash
bash scripts/10_evaluation/run.sh --run runs/my_cover
```

Read `evaluation.json`. In `modules.10_evaluation`, `pitch_check` defaults to true and runs for `auto` or an explicit nonzero transpose request. Its result is `pitch_adherence.json`. `voice_check` defaults to false. When evaluating a second trained voice, supply its own backing reference for a meaningful comparison.

Listen to the chorus and quiet passages as well. Technical validation cannot judge lyric clarity or vocal likeness.
