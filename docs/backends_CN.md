# 选择换声后端

[English](backends.md) · **简体中文** · [文档索引](README_CN.md) · [训练音色](training_CN.md)

05 对 04 选定的人声进行换声。只有短参考音频时选择**零样本**后端，有导出音色包时选择**已训练**后端。[纯翻唱](30_pure_cover_CN.md)和[主翻唱](31_style_cover_CN.md)共用这套选择方式。调性由 `request.transpose` 控制，05 额外移调为 0 半音。

## 用参考音频换声

优先选择清晰独唱。00 按秒读取 `reference_start` 和 `reference_duration`，截取 1–25 秒。零样本每次转换生成一个候选。下表为模型原生单声道输出采样率，通用 `--steps` 参数只对 Seed-VC 生效。

| `--voice-backend` | 设备 | 步数 / CFG | 输出 | 所需资产 |
|---|---|---|---|---|
| `seed_vc` | CUDA、MPS | 默认 30 / 0.7 | 44.1 kHz | [Seed-VC V1 F0、Whisper-small、BigVGAN、RMVPE、CAMPPlus](../configs/voice_models.lock.json) |
| `yingmusic_svc` | CUDA, MPS | 100 / 0.7 | 44.1 kHz | [YingMusic-SVC, Whisper-small, BigVGAN, RMVPE, CAMPPlus](../configs/yingmusic_svc_assets.lock.json) |
| `soulx_singer_svc` | CUDA | 32 / 3 | 24 kHz | [SoulX-Singer SVC, Whisper-base, RMVPE](../configs/soulx_singer_svc_assets.lock.json) |
| `vevo2` | CUDA | 32 / 1, rescale 0.75 | 24 kHz | [Amphion Vevo2 FM, Vocos, OpenAI Whisper medium](../configs/vevo2_assets.lock.json) |

先按[环境指南](setup_CN.md)准备运行环境。Apple Silicon 请按其中的 macOS 步骤安装，运行时传 `--device mps`，省略 `--gpu`。CUDA 用户在项目根目录加载环境后，**只执行所选模型对应的两条命令**。使用锁定版本的子模块和项目共用依赖。

```bash
source scripts/environment.sh

# Seed-VC
git submodule update --init third_party/seed-vc
envs/base/bin/python scripts/setup/download_voice_models.py

# YingMusic-SVC
git submodule update --init third_party/YingMusic-SVC
envs/base/bin/python scripts/setup/download_yingmusic_svc.py

# SoulX-Singer-SVC
git submodule update --init third_party/SoulX-Singer
envs/base/bin/python scripts/setup/download_soulx_singer_svc.py

# Vevo2
git submodule update --init third_party/Amphion
envs/base/bin/python scripts/setup/download_vevo2.py
```

Seed-VC 下载器会写入 `configs/seed_svc.local.yml` 和 `configs/voice_models.lock.json`。YingMusic 复用共用模型。SoulX 使用 SVC 权重，在子进程内适配注意力层，F0 覆盖整曲，Whisper 上下文最长 30 秒。若人声稀疏，检查 `conversion.json` 记录的遗漏有声帧。Vevo2 仅运行 FM 换声，采用 24 秒重叠窗口，仅在自己的子进程加载 `third_party/vevo2_runtime` 下的可选依赖。各后端需要匹配的 Whisper 版本。

将[原编曲模板](../configs/examples/cover_original.yaml)复制到 `configs/local/song.yaml` 并填写歌曲和参考音频，歌词可省略。若要重新编曲，请使用[风格模板](../configs/examples/cover.yaml)并填写歌词和曲风提示。依次执行以下命令，第一条检查依赖，第二条生成 `runs/song_ying/deliverables/final.mp3`。`--no-review` 跳过 07–09，保留评估与交付。

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review --preflight
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song_ying \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review
```

## 用训练好的音色换声

使用 CUDA 环境、完整的[导出音色包](training_CN.md)及配套资产。YingMusic LoRA 的 `--voice-profile` 指向导出的权重文件，其他后端指向 `voice.json`。任务仍需参考音频。RVC、so-vits-svc 和 Fish 的演唱音色来自模型包，任务参考用于音区分析和候选评估。

| 后端 | `--voice-mode` | 设置要点 |
|---|---|---|
| `yingmusic_svc` | `lora` | 在锁定基座上加载[`adapter.pt` 或合并后的 `model.pt`](yingmusic_lora_CN.md)，使用任务参考进行一次 100 步推理。 |
| `rvc` | `finetuned` | [RVC v2](../configs/rvc_assets.lock.json) 以 48 kHz 合成，使用 RMVPE。保留配套索引及清单。`rvc.index_rate` 默认 0.5，`rvc.protect` 默认 0.33。 |
| `so_vits_svc` | `finetuned` | [so-vits-svc 4.1](../configs/so_vits_svc_assets.lock.json) 使用 ContentVec 和 RMVPE，限一个候选。`svc.noise_scale` 默认 0.4。 |
| `fish_diffusion` | `finetuned` | [Fish Diffusion](../configs/fish_diffusion_assets.lock.json) 使用 ContentVec、Parselmouth 和 NSF-HiFiGAN。预设为 `fish.noise_predictor: plms` 和 `fish.sampler_interval: 10`。 |
| `seed_vc` | `finetuned` | 使用 V1 全量微调模型和对应人物的参考录音。 |
| `seed_vc` | `lora` | 使用绑定的 V1 底模和适配器。任务参考需与导出参考的 PCM 一致。若复用编曲并改用模型包参考，显式传入 `--voice-reference-policy profile`。 |

**双音色。** 两个音色包需使用同一后端和模式。可先分别转换主伴唱，再与单音色对照。零样本使用任务参考和 `--backing-reference`，省略两个模型包。伴唱参考从头截取，时长由任务的参考时长决定。使用 LoRA 并显式指定伴唱参考时需采用 `task` 策略。

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song_duet \
  --vocal-mode both --both-strategy separate --voice-backend rvc --voice-mode finetuned \
  --voice-profile models/voices/my_voice/rvc/v001/voice.json \
  --backing-voice-profile models/voices/harmony/rvc/v001/voice.json \
  --backing-reference data/raw/references/harmony/reference.wav \
  --voice-candidates 1 --voice-candidate-seeds 42 --no-review
```

## 复用编曲对比模型

从已成功完成 04 及其上游节点的运行创建分支。分支会校验并引用原文件，需保留源目录。任务参考和人声分轨方式也会继承。若要更换主参考或分轨方式，请新建任务。

RVC、so-vits-svc 和 Fish 都提供 `create_inference_config/run.sh`。脚本按**后端默认值 → 音色包推荐值 → 显式参数**生成 YAML。只传音色包路径时不会自动套用推荐值。使用其他后端时，请把脚本和音色包路径中的 `rvc` 同时替换为 `so_vits_svc` 或 `fish_diffusion`。

```bash
vc=scripts/05_voice_conversion
bash "$vc/fork_run.sh" --source-run runs/song_ying --run runs/song_compare
bash "$vc/rvc/create_inference_config/run.sh" \
  --voice-profile models/voices/my_voice/rvc/v001/voice.json \
  --output configs/local/compare.yaml --seed 42
bash scripts/run_baseline.sh --run runs/song_compare --from 05 \
  --config configs/local/compare.yaml --no-review
```

若对比另一个零样本后端，可新建分支，将 `--config configs/local/compare.yaml` 换成 `--voice-backend vevo2 --voice-mode zero_shot` 等参数。Fish 还提供[对比命令](../scripts/05_voice_conversion/fish_diffusion/validate/run.sh)，接受 `--run`、`--config` 和可重复的 `--compare-run`，会按需执行 05/06，要求源分轨相同。

## 查看结果

- 通过 `stage_state.json` 找到成功的运行记录。05 输出 `converted.wav` 和 `conversion.json`。独立双轨换声还要检查 `secondary/`。两轨同时转换时，静音伴唱记为 `silent_backing`。仅换伴唱模式要求有可听的伴唱。
- YingMusic LoRA 在 `conversion.json` 中核对步数和权重摘要，其他训练音色检查 `candidates.json`。比较随机种子时，候选数与种子数需一致且不能重复，如 RVC 使用 `--voice-candidates 3 --voice-candidate-seeds 42 43 44`。符合条件的候选中，ECAPA 得分最高的成为 `recommended_id`。若无候选达标，`selected_id` 仍可能指向供试听的音频，状态为 `review_required`。
- 在相同窗口、移调策略和种子下对比干声。报告 F0 误差时一并报告有声帧覆盖率。ECAPA 相似度无法证明音色身份或自然度。试听时留意辅音、长音和伴唱串音。06 会分别调整各输出的增益，严格控音量对照需统一各轨增益和总增益。
