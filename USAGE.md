# 使用说明

命令从仓库根目录执行，适用于当前 main 接口及七种音色后端。环境准备见 [环境说明](docs/03-environment.md)，权重见 [部署 Skill](skill/SKILL.md)。历史实验配置依赖作者的私有素材，不是开箱即用的输入。

## 1. 准备输入和环境

```bash
export VC_ROOT="$PWD"
source "$VC_ROOT/scripts/environment.sh"
mkdir -p configs/local
cp -n configs/examples/cover.yaml configs/local/my_cover.yaml
```

需要保留原编曲和原调时，改为复制 `configs/examples/cover_original.yaml`；默认 `cover.yaml` 用于 YuE2 新编曲。当前统一控制器在两种模式下都要求歌词文件。

编辑 `configs/local/my_cover.yaml`，填入真实源歌、UTF-8 歌词、目标人物参考人声和曲风。参考片段 1–25 秒，时间窗必须落在音频内；歌唱音域分析使用 `reference_kind: singing`。素材分离见 [分离入口](scripts/voice_data/separate/README.md)。

`configs/local/` 不提交 Git；公开模板放 `configs/examples/`。相对路径按项目根目录解析。Shell 入口加载项目内环境和缓存，无须激活系统 Conda。

## 2. 主流程 00–06

```bash
export VC_TASK="$VC_ROOT/configs/local/my_cover.yaml"
export VC_SONG_RUN="$VC_ROOT/runs/my_cover_v001"
bash scripts/run_baseline.sh --config "$VC_TASK" --until 06_mix --preflight
bash scripts/run_baseline.sh --config "$VC_TASK" --run "$VC_SONG_RUN" --until 06_mix --gpu 0
```

分步操作时 00 保存任务配置，后续使用同一 run：

```bash
bash scripts/00_prepare/run.sh --config "$VC_TASK" --run "$VC_SONG_RUN" --gpu 0
bash scripts/01_source_score/run.sh --run "$VC_SONG_RUN" --gpu 0
bash scripts/02_pitch_adaptation/run.sh --run "$VC_SONG_RUN" --gpu 0
# 仅生成编曲执行 03。原编曲从 02 接到 04。
bash scripts/03_style_generation/run.sh --run "$VC_SONG_RUN" --gpu 0
bash scripts/04_vocal_separation/run.sh --run "$VC_SONG_RUN" --gpu 0
# 选择下一节的一条 05 命令，再执行 06。
bash scripts/05_voice_conversion/zero_shot/run.sh --run "$VC_SONG_RUN" --gpu 0
bash scripts/06_mix/run.sh --run "$VC_SONG_RUN" --gpu 0
```

仅准备训练评估用的新编曲，统一入口用 `--until 04_vocal_separation`。00–04 不训练音色，也不保证 03 的声线已经是目标人物。

## 3. 05 的七种后端、九条路线

| 路线 | 入口（相对 scripts/05_voice_conversion） | 额外条件 |
|---|---|---|
| Vevo2 FM-only 零样本 | `vevo2/run.sh` | 官方 FM-only 模型 + 任务参考；固定 32 步 / CFG 1 |
| SoulX-Singer-SVC 零样本 | `soulx_singer_svc/run.sh` | 官方 SVC 模型 + 任务参考；固定 32 步 / CFG 3 |
| YingMusic-SVC 零样本 | `yingmusic_svc/run.sh` | 官方完整模型 + 任务参考；固定 100 步 |
| Seed-VC 零样本 | `zero_shot/run.sh` | 公共模型 + 任务参考 |
| Seed-VC 全量微调 | `finetuned/run.sh` | `seed_vc/<版本>/voice.json` |
| Seed-VC V1 LoRA | `lora/run.sh` | `seed_vc_lora/<版本>/voice.json` + 匹配底模/原生补丁 |
| so-vits-svc | `so_vits_svc/run.sh` | 人物导出模型 |
| RVC | `rvc/run.sh` | 人物模型 + 索引 |
| Fish Diffusion | `fish_diffusion/run.sh` | 人物扩散模型 |

四种参考音频零样本路线均使用现有 base，单候选，不启动训练。Seed-VC 默认 30 步；通用 `--steps` 不覆盖另外三路的固定官方步数。YingMusic/Seed-VC 原生 44.1 kHz，SoulX/Vevo2 原生 24 kHz；06 统一混音为 48 kHz。部署及兼容说明见 [零样本总览](docs/29_zero_shot_backends.md)。

LoRA 训练与导出按 [13 步手册](docs/25_seedvc_lora_manual.md) 操作；已有导出包直接推理：

```bash
export VC_PROFILE="$VC_ROOT/models/voices/my_voice/seed_vc_lora/r16_v001/voice.json"
bash scripts/05_voice_conversion/lora/run.sh \
  --run "$VC_SONG_RUN" --voice-profile "$VC_PROFILE" \
  --voice-candidates 1 --voice-candidate-seeds 42 --gpu 0 --preflight
bash scripts/05_voice_conversion/lora/run.sh \
  --run "$VC_SONG_RUN" --voice-profile "$VC_PROFILE" \
  --voice-candidates 1 --voice-candidate-seeds 42 --gpu 0
bash scripts/06_mix/run.sh --run "$VC_SONG_RUN" --gpu 0
```

LoRA 默认要求任务参考和导出包参考解码后的 PCM 一致。若明确借用另一人物的编曲，使用 `--voice-reference-policy profile` 采用导出包绑定的参考，并保留原任务元信息。全量微调用 `finetuned/run.sh` 和对应 profile；SVC/RVC/Fish 参数见各自 README。

多路线比较先 fork：

```bash
bash scripts/05_voice_conversion/fork_run.sh \
  --source-run "$VC_SONG_RUN" --run runs/my_cover_lora_v001
```

fork 引用经校验的 00–04 文件，保留原参考和任务元信息，必须保留源 run。需要更换目标参考时从新的 00 执行；不要在 fork 中替换参考文件。零样本 fork 示例见 [总览](docs/29_zero_shot_backends.md#compare-backends-on-the-same-arrangement)。

## 4. 训练、validation 与 test

`01_train` 更新 LoRA；`02_validate --evaluation-split validation` 选择 checkpoint；`02_validate --evaluation-split test` 仅审核同一训练身份中已被 validation 选中的一个 checkpoint。

test 可省略 `--checkpoint`，自动读取最近一次成功且哈希完整的 validation 选择。不要传空的 `"$VC_CKPT"`；未验证时先运行 validation。继续训练产生新权重后，应重新 validation，不能用旧选择证明新权重已经验证。详细命令见 [手册第 8–10 步](docs/25_seedvc_lora_manual.md)。

## 5. 产物、重跑与故障定位

```bash
bash scripts/run_baseline.sh --run "$VC_SONG_RUN" --status
```

- 主流程状态：`stage_state.json`；训练状态：`state.json`。
- attempt 内有 `command.json`、`process.log`、`outputs.json`，失败时有 `failure.json`。
- 04 的 `outputs.json` 登记目标调主唱（`vocals`）、伴唱、纯乐器及混音底轨。主唱对应 `lead.wav` 或非零移调后的 `vocals_transposed.wav`；一级分离的 `vocals.wav` 是总人声。05 输出 `converted.wav`，候选模式另有候选报告。06 输出 `final.wav`、`final.mp3` 和 `mix.json`。
- 主流程 `--force` 创建新 attempt，保留旧文件；不要改写已封存产物。
- 复制试听文件时核对源 SHA256、profile、模型模式与目标音色，防止同名文件串版。
- 评分不合格和执行失败不同，候选推荐不代表人工试听通过。

维护检查见 [CONTRIBUTING](CONTRIBUTING.md)。

## 主唱换声与原编曲

加载 environment.sh 后运行 `envs/base/bin/python scripts/setup/download_lead_duo.py` 安装双模型权重、配置和匹配的推理源码。默认生成模式保持 03 生成的调性。04 将总人声进一步拆成主唱与伴唱，05 只读取主唱，06 混回保留的伴唱和乐器。

要沿用原曲编排，可传 `--arrangement original`，或在任务 YAML 的 `request` 下添加 `arrangement` 字段。

```yaml
request:
  arrangement: original
```

02 选调后，04 在原调完成分离，再对主唱、伴唱与乐器使用相同半音数。非零移调需要 PATH 中有支持 R3 的 Rubber Band CLI（验证版本 3.3.0）和带 rubberband 滤镜的 FFmpeg。主唱使用 `rubberband -3 -F --centre-focus`，零移调直接保留音频。该模式跳过 03，完整运行会执行 10 评估和 11 交付。`--no-review` 跳过 07–09 和 11 中的附加评审包。


## YingMusic-SVC 零样本换声

05 可选择 `--voice-backend yingmusic_svc --voice-mode zero_shot`。复用已有 base 环境，采用官方 100 步；参考长度 1–25 秒，05 不额外移调。部署、fork 与验证见 [接入指南](docs/26_yingmusic_svc.md)。

## SoulX-Singer-SVC 零样本换声

选择 `--voice-backend soulx_singer_svc --voice-mode zero_shot`。沿用 base 环境，05 将同一主唱和参考解码到 24 kHz 单声道，固定官方 32 步 / CFG 3，关闭额外自动移调。部署、兼容层和验证详见 [指南](docs/27_soulx_singer_svc.md)。

## Vevo2 FM-only

05 支持 `--voice-backend vevo2 --voice-mode zero_shot`，复用现有 base，固定官方 32 步，保留原调，24 kHz 干声输出。补充依赖仅加载到 Vevo2 进程，整曲按 Whisper 有效上下文分段。部署与入口见 [接入指南](docs/28_vevo2_svc.md)。
