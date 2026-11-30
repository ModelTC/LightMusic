# 05_voice_conversion · 转换目标音色

本节点共七种后端、九条路线，使用现有 `envs/base/bin/python`。输入为 04 的主唱；输出干声交给 06，与保留的伴唱和乐器混合。默认后端仍是 Seed-VC V1。

| 后端 | 入口 | 模式 / 步数 |
|---|---|---|
| Seed-VC V1 | `zero_shot/run.sh`、`finetuned/run.sh`、`lora/run.sh` | 零样本 / 全量微调 / LoRA；默认 30 步 |
| YingMusic-SVC | `yingmusic_svc/run.sh` | 零样本，固定 100 步 |
| SoulX-Singer-SVC | `soulx_singer_svc/run.sh` | 零样本，固定 32 步 / CFG 3 |
| Vevo2 FM-only | `vevo2/run.sh` | 零样本，固定 32 步 / CFG 1 |
| so-vits-svc | `so_vits_svc/run.sh` | 人物模型，finetuned |
| RVC | `rvc/run.sh` | 人物模型和索引，finetuned |
| Fish Diffusion | `fish_diffusion/run.sh` | 人物模型，finetuned |

依赖与兼容约定见 [环境说明](../../docs/03-environment.md) 和 [零样本总览](../../docs/29_zero_shot_backends.md)。训练与导出见 [音色训练手册](../../docs/13_voice_adaptation.md) 和 [LoRA 手册](../../docs/25_seedvc_lora_manual.md)；推理入口不会隐式训练。

## 使用示例

以下以已完成 00–04 的 `runs/my_cover_v001` 为例；各模块使用同一个 `--run`，输入素材由任务配置提供。

前置条件：同一个运行目录中，下列直接依赖及其上游已成功完成，且产物和参数仍有效：[00_prepare](../00_prepare/README.md)、[04_vocal_separation](../04_vocal_separation/README.md)。

本例沿用 00 创建的运行目录，自动读取其中已保存的请求与模块配置。只执行当前模块，不自动补跑上游。

```bash
# 在项目根目录执行
source scripts/environment.sh

bash scripts/05_voice_conversion/run.sh \
  --run runs/my_cover_v001
```

示例继承 steps=30、seed=42。02 决定目标调，03 按谱生成或由 04 对原编曲分轨移调；本模块保持 Seed-VC 半音偏移为 0，关闭其自动 F0 移调。输出在 06 中再与伴奏对齐。

## 读取哪些输入

以下路径相对于 `runs/my_cover_v001/stages/`。以各模块首次成功尝试 `attempt_001` 为例；重跑后，程序按运行状态和成功清单自动读取匹配的 attempt，无需手动传文件路径。

| 上游模块 | 中间产物路径 | 本模块用途 |
| --- | --- | --- |
| `04_vocal_separation` | 04 的 `vocals` 角色：生成编曲或原编曲零移调取 `lead.wav`，原编曲非零移调取 `vocals_transposed.wav` | 待转换的人声 |
| `00_prepare` | `00_prepare/attempt_001/artifacts/reference.wav` | 孙燕姿参考片段 |

## 本模块输出

首次执行的输出目录：`runs/my_cover_v001/stages/05_voice_conversion/attempt_001/artifacts/`。

| 文件 / 目录 | 内容及下游用途 |
| --- | --- |
| `conversion.json` | 模式、音色版本、模型与输入哈希、推理参数 |
| `converted.wav` | 转换后人声；供 06 对齐和混音 |
| `source_mono.wav` | 实际送入换声模型的单声道人声；Vevo2/SoulX 为 24 kHz，Seed-VC/YingMusic 为 44.1 kHz |

## 查看记录与重跑

每次尝试在 artifacts 同级保存 `inputs.json`（本次实际读取的完整路径、生产模块与哈希）、`config.json`、`command.json`、`process.log`、`checks.json` 和成功后的 `outputs.json`。有多次尝试时，以运行目录的 `stage_state.json` 及其中记录的 attempt 为准。

重复执行示例命令会复用本模块已有的有效结果；在命令末尾加 `--force` 可只重跑本模块并创建新 attempt。上游缺失或失效时，按报错提示从相应上游模块开始执行。

本模块完成后，如需从这里继续到最终交付，在同一项目根目录执行：

```bash
bash scripts/run_baseline.sh --run runs/my_cover_v001 --from 05_voice_conversion
```

总入口先校验并复用有效的本模块及上游结果，再执行后续阶段。

业务实现：`src/music_cover/modules/voice_conversion.py`。默认模块配置：`configs/modules/05_voice_conversion.yaml`。已有运行保留初始化时的配置；调整已有运行请通过 `--config` 显式传入任务配置覆盖。

完整依赖、缓存及失败恢复说明见 [模块化说明](../../docs/09_modular_pipeline.md)。

另一个完整实例：[孙燕姿＋秋意浓＋Bossa Nova / Samba Jazz，输出 runs/lhd_test_modular](../../docs/11_modular_walkthrough.md)。该手册包含从 00 到 11 的每条命令、上下游路径和评估解读。

## Seed-VC / RVC 的微调候选

Seed-VC / RVC 微调入口默认生成三个完整候选（seed=42 时为 42、43、44），使用同一目标音色模型、源人声、参考片段和推理参数。05 保存干声与逐项指标，06 分别混音，11 交付三个 WAV/MP3。仅技术检查合格的候选参与 ECAPA 排名，优先使用推荐版本；无合格者时默认试听输出仍进入混音和后续交付，保留未通过的验收结论。零样本入口仍为单次推理；SVC/Fish 当前各一个候选。

具体命令与中间文件路径见[三个候选与推荐结果使用说明](../../docs/15_voice_candidates.md)。


## 新增 so-vits-svc 4.1 后端

支持独立歌手微调与 05 音色转换，复用已有 base 环境；Seed-VC 零样本与微调入口继续保留。SVC 目前一个候选，不支持零样本。训练数据、权重清单、完整示例及中间产物见 [SVC 接入指南](../../docs/18_so_vits_svc.md)。

## RVC 已训练歌手模型

读取同一 run 的 04 分离人声，写入 05 的 `converted.wav`、候选指标和模型哈希，供 06 混音使用。

```bash
# 在项目根目录执行
bash scripts/05_voice_conversion/rvc/run.sh \
  --run runs/my_lv_zhou_huang_qi_shan_rvc \
  --config configs/voice_inference/rvc/huang_qi_shan.yaml --gpu 0
```

新 run 应先运行 00–04 或按 [RVC 指南](../../docs/20_rvc.md)从现有 Seed-VC run 创建独立副本。模型训练入口位于 `rvc/training/00_prepare` 至 `05_export`，固定使用训练配置的最终步数模型，不要求用户比较检查点。

## Fish Diffusion 歌手模型

独立入口：[fish_diffusion](fish_diffusion/README.md)，独立训练阶段为 00_prepare→01_features→02_train→03_validate→04_export；不改变主流程 00–04。训练、推理、权重部署及完整对照命令见 [Fish 指南](../../docs/22_fish_diffusion.md)。所有 Fish 阶段使用 base Python。从原始录音亲手生成配置、模型与混音见 [13 步手册](../../docs/24_fish_diffusion_manual.md)；训练前先 create_config，最终对比报告可跳过，不影响 06 成品。


## Seed-VC V1 LoRA

LoRA 训练、导入已有 adapter、验证、导出及 05 → 06 推理见 [LoRA 使用说明](lora/README.md)。模式为 `seed_vc + lora`，训练不会由歌曲推理隐式触发。


## YingMusic-SVC 零样本

使用 `bash scripts/05_voice_conversion/yingmusic_svc/run.sh --run runs/my_song`。采用官方 100 步、单候选、任务参考，复用 base 环境；不加载 Seed-VC adapter，不额外自动移调。部署与完整验证见 [YingMusic-SVC 指南](../../docs/26_yingmusic_svc.md)。

## SoulX-Singer-SVC 零样本

使用 `bash scripts/05_voice_conversion/soulx_singer_svc/run.sh --run runs/my_song`。复用 base 环境，官方 32 步 / CFG 3，原生 24 kHz 单声道干声；06 保留原伴唱与伴奏。兼容层、权重校验和全流程命令见 [指南](../../docs/27_soulx_singer_svc.md)。

## Vevo2 FM-only

使用 `bash scripts/05_voice_conversion/vevo2/run.sh --run runs/my_cover_vevo2_v001 --gpu 0`。复用 base、官方 32 步，24 kHz 单声道输入输出；只转换主唱，保留伴唱。部署、补丁和分段约定见 [指南](../../docs/28_vevo2_svc.md)。
