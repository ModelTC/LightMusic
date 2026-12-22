---
name: music-cover-deploy
description: 部署 LightMusic，选择歌声音色，运行或恢复翻唱任务，检查交付结果并使用独立的音色训练流程。
---

# LightMusic

[English](SKILL.md) · **简体中文** · [文档索引](../docs/README_CN.md)

在同时包含 `scripts/run_baseline.sh`、`src/music_cover`、`configs/pipeline.yaml` 的项目目录内执行。修改部署前核对版本、本地改动与子模块。将音色权重、媒体、运行目录和环境快照与源码改动分开处理。

1. 查看[环境](../docs/setup_CN.md)，根据参考录音或音色包选择[后端](../docs/backends_CN.md)。Apple Silicon 显式使用 MPS。各模型的依赖放在对应运行环境。
2. 按[单曲命令](../USAGE_CN.md)选择[纯翻唱](../docs/30_pure_cover_CN.md)或[主翻唱](../docs/31_style_cover_CN.md)。歌曲文件夹走[批量转换](../README_batch_CN.md)。明确哪些声部需要换声、是否分别指定音色。独立对比使用新的运行目录。
3. 对选中阶段使用 `--plan` 和 `--preflight`。在 02 核对 `applied_semitones`。只试听可到 06，完整交付需到 11。保留被复用的源任务。
4. 明确需要训练、验证或导出时才进入[训练指南](../docs/training_CN.md)。检查数据身份和权重摘要。[YingMusic LoRA](../docs/yingmusic_lora_CN.md) 使用任务参考和导出的 `adapter.pt` 或 `model.pt`。Seed-VC LoRA 验证选模与最终测试分开。明确要采用导出包中的 Seed-VC LoRA 参考音频时才用 `--voice-reference-policy profile`。
5. 参阅[验证与恢复](../docs/operations_CN.md)。报告实际路线、模型版本、采用的移调值、产物位置和已执行的检查。分开说明技术验收与听感。传输后对照源文件摘要。
