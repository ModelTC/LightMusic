# so-vits-svc 历史实验

[English](README.md) · **简体中文** · [训练新音色](../../../../docs/training_CN.md) · [歌曲换声](../../../../docs/backends_CN.md)

这些脚本依赖 [core.py](core.py) 指定的数据集和运行目录。新克隆的仓库没有固定的歌曲样例、音频和实验检查点。部分上游运行和对照文件已清理。训练其他歌手请使用上方的训练指南。

复核已有实验时，在仓库根目录执行以下命令，校验[锁定实验资产](../../../../configs/so_vits_svc_experiments_assets.lock.json)。缺少文件时加 `--download`。附加依赖见 [requirements-svc-experiments.txt](../../../../configs/requirements-svc-experiments.txt)。

```bash
source scripts/environment.sh
envs/base/bin/python scripts/05_voice_conversion/so_vits_svc/experiments/assets.py
```

- `train.py` 用于比较编码器和学习率。只有代码、数据与配置都未改变时才用 `--resume`。`--warmstart` 新建实验并重置优化器状态。
- `sweep.py` 读取固定请求。更换输入或参数后，使用新的输出目录。`evaluate.py` 的缓存按划分隔离，先用 `select_model.py` 固定选择，再评估测试集。
- `export_selected.py` 指向固定版本，需保留已有导出。`mix_delivery.py` 复用原编曲与伴奏。只比较样例清单一致且完整的运行。
