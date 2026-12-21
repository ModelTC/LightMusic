# 准备数据集配置

[English](README.md) · **简体中文** · [训练指南](../../../docs/training_CN.md)

用 `bash scripts/voice_data/create_config/run.sh --help` 查看参数。提供[分离录音](../separate/README_CN.md)、已完成 00 与 04 的歌曲任务，以及互不重叠的验证和测试录音编号。用 `--plan` 预览，输出为数据集 YAML。so-vits-svc 全量切片训练使用训练指南中的 `train_only` 专用流程。
