# 11 · 核验与本地交付

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

汇总已选混音、任务素材、评估记录和可选的评审资料。10 完成后沿用其评审设置。控制器校验交付包后才将其发布至本地运行目录。

```bash
bash scripts/11_delivery/run.sh --run runs/my_cover
```

打开 `runs/my_cover/deliverables/listen.html`。交付包包括 `final.wav`、`final.mp3`、`checks.json`、`evaluation.json` 和 `report.md`。若启用了 07–09，还可查看 `review/`。

`vocals_before.wav` 与 `vocals_after.wav` 用于对比第一条换声轨，可以是总人声、主唱或伴唱。双轨分别换声时还可对比 `backing.wav` 和 `backing_after.wav`。
