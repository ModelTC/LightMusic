# 08 · 成品转谱

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

SheetSage2 对 06 的 `final.wav` 执行完整转谱。这份乐谱对应最终演唱，01 的旋律谱则对应原曲。

```bash
bash scripts/08_final_score/run.sh --run runs/my_cover --review
```

查看 `transcription.mid` 和 `transcription_summary.json` 中的音符数与时长。`chords.mid` 为 09 提供和弦参考。若未检测到音符，此阶段失败。转谱结果为估计值，请试听确认和弦变化。
