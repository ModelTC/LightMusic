# 04 · Separate the vocal parts

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Use the new arrangement from 03, or the original audio from 00 with the key plan from 02. Reuse existing source stems when available. Otherwise BS-RoFormer separates vocals and instruments.

```bash
bash scripts/04_vocal_separation/run.sh --run runs/my_cover --vocal-mode both --both-strategy separate
```

`joint` uses the combined vocals. `separate`, `--vocal-mode lead` and `--vocal-mode backing` require LeadDuo. Check `stem_plan.json` for converted and retained parts. The `vocals` output role refers to total vocals in joint mode and the lead in split modes.

Only the original arrangement may require an audio shift. A nonzero shift applies to every stem and needs Rubber Band R3 and FFmpeg with the `rubberband` filter.
