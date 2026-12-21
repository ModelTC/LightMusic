# 部署 LightMusic

[English](setup.md) · **简体中文** · [文档索引](README_CN.md) · [第一首歌](../README_CN.md) · [换声后端](backends_CN.md)

**已有部署？** 先做[预检](#检查部署)。首次安装请克隆仓库，再选择对应平台的步骤。克隆后请在项目根目录用 Bash 执行后续命令。Git 提供代码和资产清单，另需在本地准备 Python 环境、模型文件和音频工具。

```bash
git clone https://github.com/ModelTC/LightMusic.git
cd LightMusic
```

## Linux 与 NVIDIA CUDA

在最终路径下准备以下 Python 3.11 环境。[环境快照](../configs/environments.lock.json)记录了一套已部署的版本组合。解释器路径为 `envs/<名称>/bin/python`，[调度代码](../src/music_cover/common/resources.py)按操作选择解释器。

| 环境 | 用途 | 快照中的版本要点 |
|---|---|---|
| `control` | 总调度、音频读写和混音 | NumPy 2.2.6、SciPy、SoundFile、PyYAML |
| `sheetsage2` | 01 原曲转谱、08 成曲转谱 | NumPy 1.24.3、Transformers 4.45.2 |
| `base` | 分离、F0、YuE2、换声、训练和音色评估 | NumPy 2.2.6、Transformers 4.57.3、audio-separator 0.30.2、yue2-infer 0.1.6 |
| `separator` | 分轨复核、MIDI、评估和打包 | NumPy 1.26.4、[评审附加依赖](../configs/review-requirements.txt)、ONNX Runtime |

H100 部署采用 PyTorch 和 TorchAudio 2.8.0、CUDA 12.8。按目标机器匹配驱动、PyTorch 安装包及 FlashAttention 等原生扩展。[基础依赖](../configs/requirements-h100-base.txt)和[版本约束](../configs/constraints-h100.txt)只覆盖其中一部分。Linux 尚无完整的空机安装脚本。请在目标路径重建环境。`configs/*.installed.txt` 是环境指纹，可能含本机安装包路径，请勿直接用于 `pip install -r`。

全新部署使用默认 Seed-VC 后端时，初始化固定版本源码并安装项目的 V1 补丁。已有仓库请先查看 `git submodule status` 并检查补丁状态，保留其他本地修改。

```bash
git submodule update --init third_party/YuE third_party/seed-vc
python3 scripts/setup/apply_seed_vc_lora.py
python3 scripts/setup/apply_seed_vc_lora.py --check
source scripts/environment.sh
nvidia-smi
envs/base/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Linux 上的 YingMusic 还会导入 `torchaudio.sox_effects`。修改共用环境前，请先在 `base` 中检查该模块能否导入。其他子模块和具体权重见[后端部署](backends_CN.md)。

## Apple Silicon 与 MPS

使用原生 arm64 版 macOS、Git、`uv`、FFmpeg 和 FFprobe。若通过 Homebrew 安装音频工具，`ffmpeg-full` 与 `rubberband` 还能支持原编曲移调。

```bash
brew install uv ffmpeg-full rubberband
export PATH="$(brew --prefix ffmpeg-full)/bin:$(brew --prefix rubberband)/bin:$PATH"
bash scripts/setup/macos.sh
```

[安装脚本](../scripts/setup/macos.sh)按[各环境锁文件](../configs/macos/)准备 `control`、`sheetsage2`、`yue2-torch215`、`separator-torch215`、`seed-vc-torch215`、`review` 和 `voice-metrics`。`envs/` 须为项目自有目录。安装器会同步自有环境，对单独软链的共享环境仅做检查。按需安装部分环境可查看 `bash scripts/setup/macos.sh --help`。更新固定子模块或补丁后，执行 `envs/control/bin/python scripts/setup/prepare_macos_runtime.py`，重新组装 `envs/mps-optimized` 下的独立模型源码。

运行时传入 `--device mps` 并省略 `--gpu`。05 支持 Seed-VC V1 和 YingMusic-SVC 的 `zero_shot` 模式。若要在默认安装基础上增加 YingMusic，执行以下两条命令。09 通过 ONNX Runtime 在 CPU 上运行。

```bash
bash scripts/setup/macos.sh yingmusic
envs/control/bin/python scripts/setup/download_yingmusic_svc.py
```

## 音频工具

两个平台都需要支持 `libmp3lame` 的 FFmpeg 和 FFprobe。如果 `envs/audio-tools/bin` 下有可执行的 `ffmpeg` 和 `rubberband`，启动脚本会优先使用该目录。检查任务实际调用的工具。

```bash
source scripts/environment.sh
command -v ffmpeg ffprobe
ffmpeg -hide_banner -encoders | grep libmp3lame
```

原编曲翻唱实际移调非零时，还需要支持共振峰保持和中央声道聚焦的 Rubber Band R3 命令行工具，以及 FFmpeg 的 `rubberband` 滤镜。02 移调乐谱时需要 `third_party/YuE` 中的 ABC 工具。

```bash
rubberband -h 2>&1 | grep -E 'centre-focus|formant|-3'
ffmpeg -hide_banner -filters | grep rubberband
```

## 权重与资产锁

按阶段选择资产。下表路径均相对 `models/`。迁移模型时请同时保留配套配置、分词器、源码和声码器文件。

| 阶段 | 文件或目录 | 版本记录 |
|---|---|---|
| 01/08 转谱、03 编曲 | `SheetSage2/`、`MERT-v2-FullSong/`、`YuE2-3B/`、`YuE2-Vae/` | [生成模型版本](../configs/generation_models.lock.json) |
| 02/04 人声与伴奏分离 | `separation/model_bs_roformer_ep_317_sdr_12.9755.ckpt` 和对应 YAML | [BS-RoFormer](../configs/separation_model.lock.json) |
| 04 主伴唱分离 | `LeadDuo/`，含 anvuew、Frazer 权重和 MSST 源码 | [LeadDuo 校验值](../configs/lead_duo.lock.json) |
| 02/05/10 音高和 Seed-VC | `RMVPE/`、`Seed-VC/`、`Whisper-small/`、`BigVGAN/`、`CAMPPlus/` | [换声模型版本](../configs/voice_models.lock.json) |
| 07/09 评审 | `review/demucs/`、`review/basic_pitch.onnx` | [评审校验值](../configs/review_models.lock.json) |
| 05 已训练音色、10 可选音色检查 | SpeechBrain ECAPA 和共用的 `RMVPE/rmvpe.pt` | [评估资产](../configs/voice_training_assets.lock.json) |

以下下载可覆盖两种 Seed-VC 翻唱流程。前三个下载器会重写各自的锁文件，换声下载器还会重建 `seed_svc.local.yml`。请先备份原文件。若仅做合并人声换声且无需准备训练数据，可省略 LeadDuo。Seed-VC 文件名虽含 `whisper_base`，本项目实际使用 Whisper-small。

```bash
source scripts/environment.sh
backup=$(mktemp -d "$PWD/cache/locks.XXXXXX")
cp configs/generation_models.lock.json configs/voice_models.lock.json \
  configs/separation_model.lock.json configs/seed_svc.local.yml "$backup/"
envs/control/bin/python scripts/setup/download_models.py
envs/control/bin/python scripts/setup/download_voice_models.py
envs/control/bin/python scripts/setup/download_separator_model.py
envs/control/bin/python scripts/setup/download_lead_duo.py
diff -u "$backup/separation_model.lock.json" configs/separation_model.lock.json
git diff -- configs/generation_models.lock.json configs/voice_models.lock.json configs/seed_svc.local.yml
```

若模型或 YAML 哈希有变化，请查明原因。一级分离模型的 YAML 地址指向分支，下载器会在本地重新计算校验值。仓库版本号只能定位快照，逐文件检查可对照[已采集的资产清单](../configs/local_assets.lock.json)等可信记录。

使用 07–09 评审时，运行对应平台的命令。`--locked` 按已有锁文件校验 Demucs 和 Basic Pitch ONNX。使用已训练音色或设置 `modules.10_evaluation.voice_check: true` 时，还需安装评估资产。音色包及额外训练权重见[训练指南](training_CN.md)。各后端的 RMVPE 文件须保存在各自目录中。

```bash
# CUDA
envs/separator/bin/python scripts/setup/setup_review_assets.py --locked
# MPS
envs/review/bin/python scripts/setup/setup_review_assets.py --locked
```

两个平台按需安装评估资产。

```bash
envs/control/bin/python scripts/setup/setup_voice_training.py --scope evaluation
```

## 检查部署

自有任务请按[使用说明](../USAGE_CN.md)准备 `configs/local/my_cover.yaml`。下方 `device` 可选 `cuda` 或 `mps`。静态计划、预检和实际运行应使用相同的设备、模型、分轨方式与阶段范围。若需离线部署，请先联网实际转换一次，以便缓存分离器可能额外获取的元数据。

```bash
device=cuda
bash scripts/run_baseline.sh --device "$device" --config configs/local/my_cover.yaml --until 06 --plan
bash scripts/run_baseline.sh --device "$device" --config configs/local/my_cover.yaml --until 06 --preflight
```

静态计划列出依赖，预检检查所选工具、文件和导入项。若要实际跑通重新编曲与评审，可执行以下演示。它将下载公开歌曲和语音片段，写入 `configs/demo.json` 与 `data/demo_sources.json`。请使用新的运行目录。

```bash
envs/control/bin/python scripts/setup/prepare_demo.py
bash scripts/run_baseline.sh --device "$device" --demo --preflight
bash scripts/run_baseline.sh --device "$device" --demo --run runs/first_demo
```

试听 `runs/first_demo/deliverables/final.mp3`。失败时先从 `stage_state.json` 查到当前尝试，再看 `command.json`、`process.log` 和 `failure.json`。MPS 子进程还会在 `runtime-<操作名>.json` 记录设备和内存。03 默认内存预算为 CUDA 64 GiB、MPS 16 GiB，可根据设备和曲长调整 `--memory-budget-gib`。

如需独立快照，可执行 `envs/control/bin/python scripts/setup/capture_environment.py --output-dir cache/environment_snapshot --skip-assets`。Linux 下需要四个环境以及 YuE、Seed-VC、RVC 和 so-vits-svc 子模块。Linux 下若省略 `--output-dir`，会更新 `configs/` 中的受版本控制文件，可能造成已缓存阶段失效。
