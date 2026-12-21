# 09 · Estimate MIDI for each part

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Read the aligned stems from 07 and `chords.mid` from 08. Basic Pitch estimates pitched notes. Drum candidates come from band-limited onset detection.

```bash
bash scripts/09_stem_midi/run.sh --run runs/my_cover --review
```

See `midi.json`, `notes/`, per-part files in `midi/` and `midi/arrangement_estimate.mid`. The 120 BPM timebase preserves absolute times. It does not estimate the song tempo. Review drums and overlapping notes before editing.

Under `modules.09_stem_midi`, `onset_threshold` and `frame_threshold` default to 0.5 and 0.3. `minimum_note_ms` defaults to 90.
