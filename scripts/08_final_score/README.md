# 08 · Transcribe the finished mix

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

SheetSage2 transcribes `final.wav` from 06 with full transcription enabled. Use this score for the final performance. The melody in 01 follows the original song.

```bash
bash scripts/08_final_score/run.sh --run runs/my_cover --review
```

Check `transcription.mid` and `transcription_summary.json` for note counts and duration. `chords.mid` provides the chord guide for 09. A transcription with no notes fails this stage. Treat the result as an estimate and check chord changes by ear.
