# 更新摘要

[English](CHANGELOG.md) · **简体中文** · [验证记录](VALIDATION_CN.md)

## 尚未发布

- [YingMusic-SVC LoRA](docs/yingmusic_lora_CN.md) 支持特征提取、CUDA 训练与续训。两种导出格式均可用于单曲和批量推理。
- [纯翻唱](docs/30_pure_cover_CN.md)和[主翻唱](docs/31_style_cover_CN.md)均支持可选移调、只换主唱或伴唱、整轨换声和分轨双音色。[批量入口](README_batch_CN.md)可处理整个歌曲目录。
- Apple Silicon 新增原生 MPS 环境，支持 Seed-VC V1 和 YingMusic-SVC 零样本推理。CUDA 还支持 SoulX-Singer-SVC 与 Vevo2 FM-only。
- RVC 与 so-vits-svc 共用环境预检。批量音高提取显式传入设备。文档统一为英中双语。

## 历史版本

| 版本 | 主要内容 |
|---|---|
| 2.0 | Seed-VC V1 LoRA 训练、导入审计、检查点选择与导出 |
| 1.2 | Fish Diffusion 训练与推理 |
| 1.1 | 可迁移音色配置和可复现的训练步骤 |
| 1.0 | 在 Seed-VC 基础上增加 RVC 与 so-vits-svc |
| 0.3 | 音色微调与候选对比 |
| 0.1–0.2 | MP3、评审分轨、MIDI 和部署说明 |

完整历史实验记录与旧版命令可查 Git 历史。当前代码对应的操作见[文档索引](docs/README_CN.md)。
