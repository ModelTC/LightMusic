# 11 · Verify and package the result

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Collect the selected mix, task materials, evaluation and optional review assets. Run after 10, keeping the same review setting. The controller verifies the package before publishing it locally.

```bash
bash scripts/11_delivery/run.sh --run runs/my_cover
```

Open `runs/my_cover/deliverables/listen.html`. The package includes `final.wav`, `final.mp3`, `checks.json`, `evaluation.json` and `report.md`. Inspect `review/` if 07–09 were enabled.

`vocals_before.wav` and `vocals_after.wav` compare the first converted part, which can be total vocals, lead or backing. For two separate voices also compare `backing.wav` and `backing_after.wav`.
