# 10 · 混音检查与诊断

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

对照原曲、成品和混音记录执行检查。启用评审时要求 07–09 已成功完成。若只检查混音，可用 `--no-review` 跳过这些阶段。

```bash
bash scripts/10_evaluation/run.sh --run runs/my_cover
```

查看 `evaluation.json`。`modules.10_evaluation` 下 `pitch_check` 默认开启，在请求 `auto` 或显式非零移调时运行，结果为 `pitch_adherence.json`。`voice_check` 默认关闭。若需评估独立训练的第二音色，请提供其对应的伴唱参考。

同时试听副歌与低声段落。技术校验无法判断咬字是否清晰或音色是否相似。
