# 04 · 分离人声与伴奏

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

输入为 03 的新编曲，或 00 的原曲和 02 的选调计划。可用时复用原曲分轨，否则由 BS-RoFormer 分离总人声和伴奏。

```bash
bash scripts/04_vocal_separation/run.sh --run runs/my_cover --vocal-mode both --both-strategy separate
```

`joint` 使用总人声。`separate`、`--vocal-mode lead` 和 `--vocal-mode backing` 需要 LeadDuo。查看 `stem_plan.json` 核对要转换和保留的声部。`vocals` 输出在联合换声时代表总人声，分轨时代表主唱。

只有保留原编曲时可能需要移调音频。非零移调作用于全部轨道，需要 Rubber Band R3 和带 `rubberband` 滤镜的 FFmpeg。
