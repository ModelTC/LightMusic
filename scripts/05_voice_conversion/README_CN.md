# 05 · 转换选定声部的音色

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

根据 00 的参考或[导出的档案](../../docs/training_CN.md)转换 04 选中的声部。请沿用 04 的声部设置。该步骤执行推理，不再移调。

```bash
bash scripts/05_voice_conversion/run.sh --run runs/my_cover --voice-backend seed_vc --voice-mode zero_shot
```

参见[换声后端](../../docs/backends_CN.md)。`both` 配合 `separate` 时，零样本换声用 `--backing-reference` 指定另一份参考，训练式换声用 `--backing-voice-profile` 指定另一份档案。两轨共用后端和模式。

使用 [YingMusic LoRA](../../docs/yingmusic_lora_CN.md) 时保留任务参考，使用参数 `--voice-backend yingmusic_svc --voice-mode lora --voice-profile runs/yingmusic/lora/exports/step_002000/adapter.pt`。

核对 `converted.wav` 和 `conversion.json`。两轨分别换声时第二份结果位于 `secondary/`，若伴唱无声则标记 `silent_backing`。只换伴唱模式必须有可听见的伴唱。
