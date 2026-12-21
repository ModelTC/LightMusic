# 06 · Align and mix the vocals

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Align the converted vocals from 05 with the stems from 04. Match levels, add the accompaniment and retained parts, then limit peaks on the arrangement timeline.

```bash
bash scripts/06_mix/run.sh --run runs/my_cover
```

Listen to `final.wav` or `final.mp3` in the active attempt. Check `mix.json` for alignment warnings, selected parts and `delivery_requires_review`. If timing is uncertain, listen to consonants and entries before accepting the mix.

Set `modules.06_mix.mp3_bitrate_kbps` to 128, 160, 192 (default), 224, 256 or 320. The full launcher can stop here with `--until 06_mix`. Stage 11 creates `deliverables/`.
