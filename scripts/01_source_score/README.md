# 01 · Transcribe the source melody

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

SheetSage2 reads `source.wav` from 00 and estimates the original vocal melody. Run this stage for both arrangements.

```bash
bash scripts/01_source_score/run.sh --run runs/my_cover
```

Check `score.abc` and `events.json`. A missing voiced ABC score stops the run. The vocal events in `melody_vocal.lab` support the pitch checks in 02. All times refer to the source song. Use [08](../08_final_score/README.md) to transcribe the finished mix.
