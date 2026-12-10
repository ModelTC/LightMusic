# 当前运行环境与恢复边界

当前代码统一使用项目内解释器。各 Shell 入口加载 scripts/environment.sh，把环境、模型缓存、临时文件放在项目下；不依赖固定服务器挂载点，不需要软链接。

| 环境 | 主要用途 |
|---|---|
| envs/control/bin/python | 总入口、00 与调度 |
| envs/sheetsage2/bin/python | 01/08 转谱 |
| envs/base/bin/python | 02/04 分离与 F0、03 YuE2、05 各路线、06；音色训练与评估 |
| envs/separator/bin/python | 07 分轨、09 MIDI、评审打包 |

实际调度以 src/music_cover/common/resources.py 与当前 command.json 为准。所需环境不能仅由当前 Shell 激活名称判断。

## 已部署环境检查

```bash
source scripts/environment.sh
envs/base/bin/python -c 'import sys, torch; print(sys.executable, sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
ffmpeg -version
ffprobe -version
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --preflight
envs/base/bin/python scripts/setup/apply_seed_vc_lora.py --check
```

FFmpeg 需要 libmp3lame。YuE2 的 memory_budget_gib 通过 03 模块配置传入，H100 示例使用 64 GiB；这不是最低显存实测，不表示已验证所有 GPU。曲长与上下文会影响显存。

## 安装与版本依据

当前 H100 base 核心栈为 Python 3.11、PyTorch 2.8.0/CUDA 12.8、NumPy 2.2.6、SciPy 1.15.3、Transformers 4.57.3。参阅 [依赖清单](../configs/requirements-h100-base.txt)、[约束](../configs/constraints-h100.txt) 和 configs/environments.lock.json；01/评审环境使用各自快照，不要直接合并环境。

这些文件是已部署环境的恢复依据，不是一份经过空白机器验证的完整锁。Torch/CUDA、FlashAttention wheel、YuE2 固定源码及个别 --no-deps 安装仍需按目标机器核对。不能把 envs 原目录直接移动后宣称环境已迁移成功。历史 pip 元数据约束冲突与指定模型路径的运行验证应分别报告。

模型来源和哈希见 [权重参考](../skill/references/weights.md)。仅做 CPU 源码/CLI 回归的轻量环境见 [CONTRIBUTING](../CONTRIBUTING.md)，无需 GPU 或模型。

## 新零样本后端的兼容方式

Linux 上的 YingMusic、SoulX、Vevo2 均使用现有 base。YingMusic 复用已安装依赖；SoulX 只在后端进程内适配旧版 Transformers attention API；Vevo2 在 `third_party/vevo2_runtime` 放置固定版本的 openai-whisper、more-itertools、json5，仅在自己的进程加入 Python 路径，并校验安装文件清单。两种兼容层均不改全局 site-packages，也不直接修改固定上游源码。

Linux 上的 YingMusic-SVC 在导入官方入口时会加载 `torchaudio.sox_effects`，即使只生成干声也需要该模块。在 RTX 5090 上验证的组合是 PyTorch 和 TorchAudio 2.8.0+cu128。该机的 2.9.1+cu128 环境缺少此模块。可先用实际任务的环境运行以下预检，无需替换其他模型的依赖。

```bash
bash scripts/run_baseline.sh --demo --stage 05 --voice-backend yingmusic_svc --gpu 1 --preflight
```

公开的 `configs/environments.lock.json` 是历史采集快照，新后端来源及额外依赖见各自 `*_assets.lock.json`，不要为了补上模型名字重写旧环境指纹。2026-11-30 Vevo2 部署前后的 base 包清单逐字节一致；这是本次部署结果，不保证未知环境无需检查即可运行。

使用 [零样本总览](29_zero_shot_backends.md) 中的所选后端预检和入口。非零原编曲移调还需要 Rubber Band R3 与 FFmpeg rubberband 滤镜；零移调不调用该工具。项目可以在 `envs/audio-tools/bin` 提供音频命令，实际可用工具以 PATH 和预检为准。

## 取证与缓存身份

```bash
envs/base/bin/python scripts/setup/capture_environment.py \
  --output-dir cache/environment_snapshot --skip-assets
```

指定 output-dir 生成独立快照，不更新 configs 里的运行身份锁；省略该参数会更新锁文件。configs/*.installed.txt 为原始 pip freeze 取证，可能有本地 wheel URL，不能直接用作安装清单。它们参与缓存校验，不应为了格式整齐随意改写。

旧 H200、系统 Conda 路径和原实验成绩保留在 [历史验证](../VALIDATION.md) 及历史专题文档，不能作为当前解释器路径说明。新增 LoRA 手动流程见 [13 步手册](25_seedvc_lora_manual.md)。

## Apple Silicon 本机推理

在项目根目录使用 arm64 版 Python、uv 和 FFmpeg。以下命令准备生成编曲、Seed-VC 换声和评审所用的环境。可以给安装脚本传入环境名，只安装本次使用的部分。

```bash
bash scripts/setup/macos.sh
bash scripts/setup/macos.sh --help
```

如果单个环境目录是软链，安装脚本只核对所选路线的锁定版本，并保留共享环境中的额外包。版本不符时，改用项目自有环境，或单独更新共享环境。

下载完整生成编曲和评审所需的资产时，在项目根目录运行以下命令。已有部署可直接对所选阶段运行预检。评审安装命令按仓库锁文件校验 Demucs 和 Basic Pitch，说话人评估只需 evaluation 权重。

```bash
envs/control/bin/python scripts/setup/download_models.py
envs/control/bin/python scripts/setup/download_separator_model.py
envs/control/bin/python scripts/setup/download_voice_models.py
envs/control/bin/python scripts/setup/download_lead_duo.py
envs/review/bin/python scripts/setup/setup_review_assets.py --locked
envs/control/bin/python scripts/setup/setup_voice_training.py --scope evaluation
```

YingMusic-SVC 复用 Seed-VC 的解释器。运行 `bash scripts/setup/macos.sh yingmusic` 安装该路线，用 `envs/control/bin/python scripts/setup/download_yingmusic_svc.py` 下载模型。预检和执行传入相同的任务配置、设备和阶段。

```bash
envs/control/bin/python scripts/setup/prepare_demo.py
bash scripts/run_baseline.sh --device mps --demo --preflight
bash scripts/run_baseline.sh --device mps --demo --run runs/mac-demo
bash scripts/run_baseline.sh --resume runs/mac-demo --stage 05 --device mps
```

Apple M5 上的整曲换声已验证 Seed-VC V1 和 YingMusic-SVC。

安装脚本在 `envs/mps-optimized` 组装所选路线的 YuE、Seed-VC 或 YingMusic-SVC 推理代码。组装以当前 LightMusic 提交记录的子模块版本为准。本地实验分支不会改变组装版本。如缺少锁定的提交，请先用 `git submodule update --init` 同步所需子模块。更新子模块或其兼容补丁后，运行 `envs/control/bin/python scripts/setup/prepare_macos_runtime.py` 重新组装模型源码。各阶段的 `command.json` 记录实际解释器和参数。MPS 模型子进程将前向设备、耗时和采样得到的内存峰值写入各自的 `runtime-<operation>.json`，控制程序将每次调用的记录保存在 `command.json` 对应的 `backend_commands` 条目中。09 转谱使用 ONNX Runtime 的 CPU 执行器。

原编曲非零移调使用 Rubber Band R3 处理主唱，并通过 FFmpeg 的 rubberband 滤镜分别处理伴唱和伴奏。Homebrew 环境可用下列命令启用这两项工具。

```bash
git submodule update --init -- third_party/YuE   # 第 02 阶段使用其中的 ABC 转调脚本
brew install ffmpeg-full rubberband
export PATH="$(brew --prefix ffmpeg-full)/bin:$(brew --prefix rubberband)/bin:$PATH"
rubberband --version
ffmpeg -hide_banner -filters | grep rubberband
```
