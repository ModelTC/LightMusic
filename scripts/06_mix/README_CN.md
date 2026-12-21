# 06 · 人声对齐与混音

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

将 05 的换声轨与 04 的分轨对齐，匹配电平，混入伴奏和保留声部，再按本次编曲的时间轴控制峰值。

```bash
bash scripts/06_mix/run.sh --run runs/my_cover
```

在当前 attempt 试听 `final.wav` 或 `final.mp3`。查看 `mix.json` 的对齐提示、所选声部和 `delivery_requires_review`。若时序不确定，重点试听辅音与人声起点。

`modules.06_mix.mp3_bitrate_kbps` 可设为 128、160、192（默认）、224、256 或 320。统一入口用 `--until 06_mix` 可停在这里。11 才会创建 `deliverables/`。
