# 07 · 生成评审分轨

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

使用 06 的最终混音、增益处理后的人声与乐器轨，以及 `mix.json`，生成对齐的评审分轨。`--review` 开启 07–09。

```bash
bash scripts/07_stem_separation/run.sh --run runs/my_cover --review
```

查看 `stems.json`，试听 `audio/` 下的 WAV 文件。若要重建混音，只叠加 `leaf_sum_roles` 所列的 10 条轨道。把 12 条轨道全部相加会重复叠加父轨。联合换声时主唱轨承载总人声，伴唱轨静音。
