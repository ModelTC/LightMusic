# 文档索引

从 [英文 README](../README.md) 或 [中文 README](../README_CN.md) 开始。当前开发分支为 main，项目版本 v2.0；近期接入按未发布变更记录，实际验收日期见 [VALIDATION](../VALIDATION.md)。

## 当前入口

| 任务 | 文档 |
|---|---|
| 运行、编曲模式、恢复和 fork | [USAGE](../USAGE.md)、[故障处理](04-runbook.md) |
| 系统结构与文件契约 | [架构](01-architecture.md)、[契约](02-contracts.md) |
| 环境及资产准备 | [环境](03-environment.md)、[部署参考](../skill/references/deployment.md)、[权重命令](../skill/references/weights.md) |
| 四种参考音频零样本后端 | [总览（英文）](29_zero_shot_backends.md) |
| YingMusic-SVC / SoulX-Singer-SVC / Vevo2 | [YingMusic](26_yingmusic_svc.md)、[SoulX](27_soulx_singer_svc.md)、[Vevo2](28_vevo2_svc.md) |
| Seed-VC 全量微调与 LoRA | [全量微调](13_voice_adaptation.md)、[LoRA 13 步手册](25_seedvc_lora_manual.md) |
| 训练式 SVC / RVC / Fish | [SVC](18_so_vits_svc.md)、[RVC](20_rvc.md)、[Fish 手册](24_fish_diffusion_manual.md) |
| 候选、评估与交付 | [候选](15_voice_candidates.md)、[指标定义](05-evaluation.md)、[交付](21_delivery.md) |
| GitHub 提交准备 | [CONTRIBUTING](../CONTRIBUTING.md)、[仓库与数据边界](08-repository.md) |

## 历史记录与专题

[VALIDATION](../VALIDATION.md) 和 [CHANGELOG](../CHANGELOG.md) 按日期/版本保存实际结果；旧实验的机器路径、歌曲、模型档案和分数不代表新机器已具备相同素材。公开任务模板在 `configs/examples/`，个人配置在 `configs/local/`。

[早期模块说明](09_modular_pipeline.md)、[逐阶段演示](11_modular_walkthrough.md)、[模型明细](12_model_weights.md)、[v0.3 演示](17_v03_walkthrough.md) 含较早版本的操作记录。当前新部署以本页“当前入口”和源码 CLI 为准。

[音色训练验证](14_voice_adaptation_validation.md)、[收敛实验](16_voice_convergence_validation.md)、[SVC 优化](19_svc_optimization.md)、[Fish 优化](23_fish_diffusion_optimization.md) 保留各自实验范围。更早的设计与旧 README 放在 [archive](archive/README.md)。历史证据保留原貌，不为了统一文风改写已封存的日志、数据或哈希。
