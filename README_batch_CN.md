# 批量纯翻唱

[English](README_batch.md) · **简体中文** · [首页](README_CN.md) · [流程图](docs/30_pure_cover_CN.md)

在[已部署的 Linux / CUDA 服务器](docs/setup_CN.md)上使用 RVC、so-vits-svc 或 YingMusic-SVC。脚本保留原编曲，无需歌词，跳过转谱和重新编曲，输出 48 kHz 双声道、320 kbps MP3。

## 试跑一个目录

在仓库根目录执行。请用可信且与 LightMusic 匹配的推理权重及配套文件替换示例路径。`--dry_run` 检查文件发现、路径和设置。去掉该参数开始换声。

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals \
  --output_dir outputs/voice_conversion --backend rvc \
  --model_path models/voices/lead/model.pth --gpu 0 --dry_run
```

脚本递归扫描并保留子目录结构。支持 MP3、WAV、FLAC、M4A、AAC、OGG、Opus、AIFF 和 WMA，跳过隐藏文件和输入软链接。同一文件夹若同时有 `song.wav` 和 `song.mp3`，请先改名避免输出冲突。

将 [configs/batch_voice.json](configs/batch_voice.json) 复制到 `configs/local/batch.json`，填写自己的模型权重和音域参考路径。脚本会自动使用这份私有配置。命令行显式传入的 `--defaults 文件路径` 优先级最高。JSON 内的路径相对仓库根目录，命令行路径相对启动目录。

| 后端 | 需要的文件与覆盖参数 |
|---|---|
| `--backend rvc` | RVC v2 48 kHz 权重、匹配的 JSON 和 `added.index` 或权重同名 `.index`。用 `--rvc_config`、`--index_path` 指定文件，或用 `--no_index` 关闭检索。 |
| `--backend svc` | so-vits-svc 4.1 权重和匹配的 JSON。可用 `--svc_config` 指定配置。多音色模型需用 `--speaker` 选择音色。 |
| `--backend yingmusic_svc` | 安装官方模型资源，用 `--yingmusic-reference` 指定一段 1–25 秒、44.1 kHz 的单声道音色参考。 |
| `--backend both` | 分别用 `--rvc_model` 和 `--svc_model` 指定权重。只分离一次，分别输出到 `01_RVC/` 和 `02_so-vits-svc/`。 |

对于 RVC 和 so-vits-svc，脚本在权重同目录查找 `model_config.json` 或 `config.json`。权重位于 `checkpoints/` 或 `weights/` 时还会查找上一级。RVC 索引也按此规则查找。

## YingMusic-SVC LoRA 与零样本推理

下面用[训练好的 LoRA 适配器](docs/yingmusic_lora_CN.md)给总人声统一换声，保持原调。混音后的 MP3 和换声后的干声 WAV 分开保存。

```bash
python3 batch_voice_convert.py --input-dir data/batch/originals \
  --output-dir outputs/voice_conversion/ying --audit_dir runs/yingmusic/dry \
  --backend yingmusic_svc --yingmusic-reference data/raw/references/lead/voice.wav \
  --yingmusic-adapter runs/yingmusic/lora/exports/step_002000/adapter.pt \
  --vocal-mode both --both-strategy joint --transpose 0 --gpu 0
```

使用合并权重时，将适配器参数换成 `--model-path runs/yingmusic/lora/exports/step_002000/model.pt`。两个参数互斥。零样本推理时省略这两个参数。对比不同版本时，请保留相同的 `--yingmusic-reference`，并为各版本分别指定成品和干声目录。`--range-reference` 仅用于自动移调。

选择 `--both-strategy separate` 后，可用 `--backing-model` 为伴唱指定另一份合并后的 LoRA 权重。主伴唱共用音色参考。每首歌的 `.lm/` 报告记录参考音频与权重的哈希、训练步数，以及尾部补齐或裁剪的采样点数，最多 1,024 个。

## 双音色与自动选调

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals --output_dir outputs/duet \
  --backend rvc --model_path models/voices/lead/model.pth \
  --vocal-mode both --both-strategy separate --backing-model models/voices/backing/model.pth \
  --transpose auto --range-reference data/raw/references/lead/range.wav
```

- `--vocal-mode both` 选择主伴唱两轨。默认 `--both-strategy joint` 将总人声统一换声，`separate` 则分别处理。`--vocal-mode lead` 或 `--vocal-mode backing` 只换一轨。所有拆分声部的模式都需要 LeadDuo。
- 指定独立伴唱音色时只能选一个后端。第二份权重独立查找配套文件。可用 `--backing-config`、`--backing-index`（RVC）或 `--backing-speaker`（SVC）。同一 SVC 模型内用两种音色时请分别指定两个说话人。
- `--transpose 0` 保持原调。固定移调支持 −12 到 +12 半音。`auto` 用 RMVPE 比较原曲总人声和参考音域。批量入口在说话参考置信度低时也直接使用推荐值，无推荐时才保留原调。[单曲入口](USAGE_CN.md)在置信度不足时可能保留原调。所有轨道共用同一个移调量。自动和非零移调需要 Rubber Band R3 及带 `rubberband` 滤镜的 FFmpeg。

## 续跑与检查

请保留输出旁的 `.lm/`。再次运行时任务与 MP3 哈希均匹配的歌曲会跳过。同名结果不同，请换输出目录或明确加上 `--overwrite`。失败时查看 `conversion_*.tsv` 和 `.lm/*.error.json`。任一歌曲失败时批次返回非零退出码。

`--audit_dir` 可保留转换后的干声，`--cache_dir` 可保留分轨缓存。这两个目录必须放在输入树外。分两步执行时，请保持声部和缓存参数一致。

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals --stage separate --cache_dir cache/stems
python3 batch_voice_convert.py --input_dir data/batch/originals --stage convert --cache_dir cache/stems \
  --backend both --rvc_model models/voices/lead/model.pth --svc_model models/voices/svc/G.pth \
  --output_dir outputs/compare
```

多卡处理同一份固定文件列表时，可分别使用 `--gpu 0 --shard 1/2` 和 `--gpu 1 --shard 2/2`。避免并发写入同一输出文件。

## 可选的 SSH 客户端

macOS 或 Linux 需 Python 3.9+、SSH 和 rsync。GPU 服务器也需要 rsync。输入与输出目录位于本地。SSH 客户端会转发 YingMusic 音色参考和权重参数。仓库、任务目录、模型、音色参考和 LoRA 权重请填写服务器上的路径。如需保留干声 WAV，请直接在服务器上运行 `batch_voice_convert.py` 并指定 `--audit_dir`。

```bash
python3 batch_remote.py --host user@gpu-host --port 22 --repo /srv/LightMusic \
  --remote_dir /srv/jobs/cover --input_dir ./originals --output_dir ./converted \
  --backend rvc --model_path /srv/voices/lead/model.pth
```

客户端上传选中音频并运行服务器脚本。成功后下载 MP3 并核验哈希。远端保留输入和结果供续跑。`--overwrite` 同时允许本地和远端覆盖。
