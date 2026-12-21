# Prepare a dataset configuration

**English** · [简体中文](README_CN.md) · [Training](../../../docs/training.md)

Use `bash scripts/voice_data/create_config/run.sh --help` to inspect the flags. Supply the [recordings](../separate/README.md), a source song run with stages 00 and 04 complete, and distinct validation and test recording IDs. Preview with `--plan`. The output is a dataset YAML. For so-vits-svc training on all clips, use the dedicated `train_only` procedure in the training guide.
