# 02 · 选择歌曲调性

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

读取 01 的旋律谱。自动或非零移调时，先分离原曲人声，再用 RMVPE 比较原唱和音域参考的音高。使用歌唱参考时，将 `modules.02_pitch_adaptation.reference_kind` 设为 `singing`。

```bash
bash scripts/02_pitch_adaptation/run.sh --run runs/my_cover --transpose auto
```

`--transpose 0` 复制原谱并跳过音高分析。可用 −12 到 +12 的整数固定移调。`auto` 默认搜索 −6 至 +6 半音，参考是说话录音或依据不足时可能保留原调。若有更长的歌唱参考，可在本模块的 `range_references` 填写文件列表。

在 `transposition.json` 查看 `applied_semitones`。03 根据 `score_transposed.abc` 生成新编曲。原编曲流程由 04 根据该计划移调音频。
