# Separate training recordings

**English** · [简体中文](README_CN.md) · [Training](../../../docs/training.md)

Run `bash scripts/voice_data/separate/run.sh --help` at the repository root. BS-RoFormer separates vocals from instruments. The two lead models estimate the lead, then subtraction gives the backing track. Use a new output directory and inspect the recordings and their manifest before [creating the dataset configuration](../create_config/README.md).
