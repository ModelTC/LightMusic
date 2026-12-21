# 分离训练录音

[English](README.md) · **简体中文** · [训练指南](../../../docs/training_CN.md)

在仓库根目录执行 `bash scripts/voice_data/separate/run.sh --help`。BS-RoFormer 分离总人声与乐器，两个主唱模型估计主唱，再相减得到伴唱。使用新输出目录，核对录音和清单后再[创建数据配置](../create_config/README_CN.md)。
