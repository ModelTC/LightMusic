# 01 · 原曲旋律转谱

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

SheetSage2 读取 00 的 `source.wav`，估算原曲人声旋律。两种编曲模式都需要此阶段。

```bash
bash scripts/01_source_score/run.sh --run runs/my_cover
```

检查 `score.abc` 和 `events.json`。若未产出包含声部的 ABC 乐谱，流程会停止。02 使用 `melody_vocal.lab` 中的音符事件检查音高。此处时间均对应原曲。成品转谱见 [08](../08_final_score/README_CN.md)。
