# LightMusic

[English](README.md) · **简体中文**

LightMusic 支持保留原编曲换声，也可以先重新编曲再换声。先选工作流，再决定替换哪些声部。

| 目标 | 入口 | 指南 |
|---|---|---|
| 保留原唱的演唱时序与伴奏 | `--arrangement original` | [纯翻唱流程图和节点](docs/30_pure_cover_CN.md) |
| 让 YuE2 生成新编曲，再替换其中的人声 | `--arrangement generated` | [主翻唱流程图和节点](docs/31_style_cover_CN.md) |
| 不提供歌词，用 RVC、so-vits-svc 或 YingMusic-SVC 转换整个文件夹 | `batch_voice_convert.py` | [CUDA 批量换声](README_batch_CN.md) |

## 第一首歌

按[部署与模型下载指南](docs/setup_CN.md)准备环境，以下命令均在**已部署的仓库根目录**执行。示例保留原编曲，使用 Seed-VC V1 零样本换声。请准备原曲和一段至少含 10 秒清晰人声的目标音色录音。纯翻唱可省略歌词。

```bash
bash scripts/run_baseline.sh --arrangement original \
  --song data/raw/songs/my_song.mp3 \
  --reference data/raw/references/my_voice/reference.wav --reference-duration 10 \
  --transpose 0 --until 06_mix --run runs/first_cover
```

Linux 默认使用 CUDA 的 0 号卡。Apple Silicon 请在命令末尾加 `--device mps`。Mac 原生换声支持 Seed-VC V1 和 YingMusic-SVC 两种零样本路线。

试听 `runs/first_cover/stages/06_mix/attempt_001/artifacts/final.mp3`。如需评估和打包这版混音，在同一台机器上继续执行。

```bash
bash scripts/run_baseline.sh --run runs/first_cover --from 10_evaluation --no-review
```

核验后的成品位于 `runs/first_cover/deliverables/`。如需额外导出分轨、成品乐谱和 MIDI，将 `--from 10_evaluation --no-review` 换成 `--from 07_stem_separation --review`。

## 尝试其他版本

对比不同设置时，请为每版指定新的 `--run` 目录。新任务默认在原调上统一转换总人声，任务配置可覆盖默认值。

- **只换主唱或伴唱**，使用 `--vocal-mode lead` 或 `--vocal-mode backing`。
- **主伴唱分别换声**，使用 `--vocal-mode both --both-strategy separate`。零样本模式用 `--backing-reference` 指定第二个音色，训练式模型使用导出的音色档案。
- **自动选调**，使用 `--transpose auto`，按[使用说明](USAGE_CN.md)设置歌唱音域参考，在 02 阶段查看实际采用的 `applied_semitones`。
- **[YingMusic-SVC LoRA](docs/yingmusic_lora_CN.md)**，使用干声切片在 CUDA 上训练适配器，并用于单曲或批量换声。

[使用说明](USAGE_CN.md)介绍任务模板、七种后端、移调设置与断点恢复。导出训练音色见[训练指南](docs/training_CN.md)，更多指南见[文档目录](docs/README_CN.md)。
