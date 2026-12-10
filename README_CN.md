# LightMusic

[English](README.md) | **简体中文**

LightMusic 是模块化的音乐改编与歌唱音色转换流水线。输入歌曲、歌词和目标参考人声，可以用 YuE2 生成新编曲，也可以保留原编曲；随后转换主唱，混回保留的伴唱与乐器，输出对齐的 WAV/MP3。

默认开发分支为 **main**。项目版本仍为 **v2.0**，近期模型接入记在 [CHANGELOG](CHANGELOG.md) 的“未发布”部分。Seed-VC 路线使用 **V1**；项目版本号与模型版本号不同。

## 已接入的音色转换后端

05 共 **七种后端、九条路线**，推理均复用现有 `envs/base`。训练是独立的显式操作。

| 后端 / CLI 值 | 支持模式 | 音色输入 | 指南 |
|---|---|---|---|
| Seed-VC V1 / `seed_vc` | `zero_shot`、`finetuned`、`lora` | 参考人声；训练模式另需导出档案 | [零样本总览](docs/29_zero_shot_backends.md)、[全量微调](docs/13_voice_adaptation.md)、[LoRA](docs/25_seedvc_lora_manual.md) |
| YingMusic-SVC / `yingmusic_svc` | `zero_shot` | 参考人声 | [接入指南](docs/26_yingmusic_svc.md) |
| SoulX-Singer-SVC / `soulx_singer_svc` | `zero_shot` | 参考人声，使用 SVC 权重 | [接入指南](docs/27_soulx_singer_svc.md) |
| Vevo2 FM-only / `vevo2` | `zero_shot` | 参考人声，使用 FM-only 路线 | [接入指南](docs/28_vevo2_svc.md) |
| so-vits-svc / `so_vits_svc` | `finetuned` | 人物模型导出档案 | [指南](docs/18_so_vits_svc.md) |
| RVC / `rvc` | `finetuned` | 人物模型导出档案及索引 | [指南](docs/20_rvc.md) |
| Fish Diffusion / `fish_diffusion` | `finetuned` | 人物扩散模型导出档案 | [指南](docs/24_fish_diffusion_manual.md) |

YingMusic 固定官方 **100 步**，SoulX 固定 **32 步 / CFG 3**，Vevo2 固定 **32 步 / CFG 1**。Seed-VC 默认 **30 步**。通用 `--steps` 只作用于 Seed-VC，不覆盖另外三路预设。05 不再额外移调；原生采样率、参考处理及补丁见 [零样本后端总览](docs/29_zero_shot_backends.md)。

## 流程

```text
00 准备 → 01 原曲转谱 → 02 音区分析 / 选调
                         ├─ generated：03 YuE2 编曲 → 04 分离
                         └─ original： 04 分离 / 分轨移调
04 主唱 + 伴唱 + 乐器 → 05 主唱换声 → 06 对齐混音
→ 07 评审分轨 → 08 成品转谱 → 09 分轨 MIDI → 10 评估 → 11 交付
```

04 在总人声上运行两个 Karaoke BS-RoFormer，平均其主唱估计。05 只转换主唱，06 混回伴唱和乐器。`original` 模式跳过 03；`--transpose 0` 保持原调，`auto` 按音域分析选调。

只需歌曲成品时运行到 `--until 06_mix`；`--no-review` 跳过 07–09，但仍执行 10–11。05 输出 `converted.wav` 与 `conversion.json`，06 输出 `final.wav`、`final.mp3` 和 `mix.json`，11 生成核验后的 `deliverables/`。

## 获取代码与部署依赖

Apple Silicon 可通过 `--device mps` 运行原生工作流，零样本换声支持 Seed-VC V1 和 YingMusic-SVC。[Mac 安装与样例](docs/03-environment.md#apple-silicon-本机推理)

```bash
git clone --branch main https://github.com/ModelTC/LightMusic.git
cd LightMusic
git submodule update --init third_party/YuE third_party/seed-vc
python3 scripts/setup/apply_seed_vc_lora.py
```

按所选路线初始化其他子模块。YingMusic、SoulX、Vevo2 的命令见 [零样本部署总览](docs/29_zero_shot_backends.md)；SVC/RVC/Fish 使用各自指南。

运行前按 [环境说明](docs/03-environment.md)、[部署参考](skill/references/deployment.md) 和 [资源准备命令](skill/references/weights.md) 部署项目内环境、音频工具及所选模型。已验证 GPU 环境为 H100、Python 3.11、Torch/Torchaudio 2.8.0 / CUDA 12.8、Transformers 4.57.3。这是已部署环境证据，不是最低硬件要求或经过空白机器验证的一键安装器。历史 `*.installed.txt` 是取证快照，不应直接作为 pip 安装清单。

YingMusic、SoulX 复用已有 base 包；Vevo2 的补充依赖放在 `third_party/vevo2_runtime`，只在自己的后端进程加载。兼容层不修改全局 Transformers，不新建环境。权重、录音、环境、缓存和生成音频不进入 Git。

## 已部署环境快速开始

从仓库根目录执行。保留原编曲时复制公开模板，填写自己的歌曲、UTF-8 歌词和参考人声：

```bash
source scripts/environment.sh
mkdir -p configs/local
cp -n configs/examples/cover_original.yaml configs/local/my_cover.yaml
# 编辑 my_cover.yaml，填写实际输入路径和有效的参考时间窗。
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --voice-backend vevo2 --voice-mode zero_shot --until 06_mix --preflight
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/my_cover_v001 --voice-backend vevo2 --voice-mode zero_shot \
  --until 06_mix --gpu 0
```

使用 YuE2 新编曲时改用 `configs/examples/cover.yaml`。其他换声模型按表格替换后端，并先准备对应资产。当前统一控制器在两种编曲模式下均需要歌词文件。通过 `reference_start`、`reference_duration` 明确选择 1–25 秒的目标人声片段。

首次成品位于 `runs/my_cover_v001/stages/06_mix/attempt_001/artifacts/final.mp3`。重跑后以 `stage_state.json` 中的有效 attempt 为准。继续执行评估与交付：

```bash
bash scripts/run_baseline.sh --run runs/my_cover_v001 --from 10_evaluation --no-review --gpu 0
```

多模型对照先 [fork 经过校验的 00–04](docs/29_zero_shot_backends.md#compare-backends-on-the-same-arrangement)，再运行新的 05。fork 保留原参考，并依赖源 run；更换目标参考时应从新的 00 建立任务。

## 验证与文档

当前接入工作树于 2026-11-30 通过 **335 项 CPU 回归**、Vevo2 实际整曲转换和 **05→06→10→11** 验收。[验证记录](VALIDATION.md) 区分 CPU 检查与 GPU 实测，并记录统一条件下的四模型 ECAPA/F0 对比。单首歌曲指标不代表通用模型排名或主观听感。

| 任务 | 文档 |
|---|---|
| 选择、部署零样本后端 | [总览（英文）](docs/29_zero_shot_backends.md) |
| 分步运行、选择编曲、恢复与 fork | [使用说明](USAGE.md)、[架构](docs/01-architecture.md)、[契约](docs/02-contracts.md) |
| 音色训练与导出 | [全量微调](docs/13_voice_adaptation.md)、[LoRA 手册](docs/25_seedvc_lora_manual.md)、上表各后端指南 |
| 评估与交付 | [指标口径](docs/05-evaluation.md)、[交付指南](docs/21_delivery.md)、[验证记录](VALIDATION.md) |
| 准备 GitHub 提交 | [贡献指南](CONTRIBUTING.md)、[仓库边界](docs/08-repository.md) |
| 浏览当前与历史文档 | [文档索引](docs/README.md)、[部署 Skill](skill/SKILL.md) |

自动指标用于诊断，歌词、音色感知及音乐质量仍需人工试听。
