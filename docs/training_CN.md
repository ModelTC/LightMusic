# 训练与导出音色

[English](training.md) · **简体中文** · [文档索引](README_CN.md) · [选择后端](backends_CN.md)

**[YingMusic-SVC LoRA](yingmusic_lora_CN.md)** 有独立的特征提取、训练和导出步骤，直接从干声切片开始。下文介绍使用 `voice.json` 音色包的其他方案。

训练独立于歌曲流程。已有 `voice.json` 音色包或只有一段短参考音频时，可直接查看[换声指南](backends_CN.md)。以下训练脚本使用 [CUDA 环境](setup_CN.md)。在项目根目录用 Bash 执行。

| 目标 | `scripts/05_voice_conversion/` 下的训练目录 | `models/voices/<voice_id>/` 下的导出目录 |
|---|---|---|
| 带检索索引的 RVC v2 | `rvc/training` | `rvc/<version>/` |
| so-vits-svc 4.1 | `so_vits_svc/training` | `so_vits_svc/<version>/` |
| Fish Diffusion | `fish_diffusion/training` | `fish_diffusion/<version>/` |
| Seed-VC V1 全量微调 | `finetuned/training` | `seed_vc/<version>/` |
| Seed-VC V1 LoRA 适配器 | `lora/training` | `seed_vc_lora/<version>/` |

## 1. 准备所选模型

先安装歌曲流程和人声分离共用模型。已训练音色的评估依赖 `models/RMVPE/rmvpe.pt` 和 ECAPA，即使只生成一个候选也需要。首次下载[锁定资产](../configs/voice_training_assets.lock.json)，已有文件可加 `--check-only` 仅做校验。

```bash
source scripts/environment.sh
vc=scripts/05_voice_conversion
envs/base/bin/python scripts/setup/setup_voice_training.py --scope evaluation
```

下列命令按模型择一执行。RVC 和 SVC 安装脚本去掉 `--download` 即可只校验文件。预检用 `--scope all` 时包括分离和音频工具，已完成分离可用 `--scope training`。已有 RVC/SVC 导出且只需推理时，安装时省略 `--training`，预检用 `--scope inference`。

**RVC**

```bash
git submodule update --init third_party/rvc
envs/base/bin/python scripts/setup_rvc.py --training --download
bash "$vc/rvc/preflight/run.sh" --scope all --gpu 0
```

**so-vits-svc**

```bash
git submodule update --init third_party/so-vits-svc
envs/base/bin/python scripts/setup_svc.py --training --download
bash "$vc/so_vits_svc/preflight/run.sh" --scope all --gpu 0
```

**Fish Diffusion**

```bash
bash "$vc/fish_diffusion/download_assets/run.sh"
bash "$vc/fish_diffusion/preflight/run.sh" --scope training --model-load --gpu 0
```

下载器可通过 `--cache-dir` 读取本地缓存的权重。它获取固定版本的源码并应用[兼容补丁](../patches/fish_diffusion/base.patch)。`--model-load` 在指定 GPU 上检查模型能否加载。

**Seed-VC V1 全量微调和 LoRA** 都依赖[后端指南](backends_CN.md)中的 44.1 kHz、带 F0 条件的底模。训练与评估资产包括 OpenVoiceV2、`se_db.pt` 和 ECAPA。全新仓库需安装固定的 LoRA 补丁，已有环境先执行 `python3 scripts/setup/apply_seed_vc_lora.py --check` 检查。

```bash
python3 scripts/setup/apply_seed_vc_lora.py
envs/base/bin/python scripts/setup/setup_voice_training.py --scope all
```

## 2. 准备录音和评估歌曲

先运行[纯翻唱](30_pure_cover_CN.md)或[主翻唱](31_style_cover_CN.md)，评估歌曲使用 `--vocal-mode lead --until 04`，省略伴唱专用参数。00 使用目标歌手的参考片段，04 需有清晰主唱。保留这次歌曲运行，供模型验证时使用。下例的源目录里有 `train01/original.wav`、`val01/original.wav`、`test01/original.wav` 和 `ref01/original.wav`。请替换成真实录音编号，按需添加训练录音，并排除参考录音。

```bash
voice=my_voice
version=v001
song=runs/my_cover
recordings="data/voice_training/$voice/$version/recordings"
dataset="data/voice_training/$voice/$version/dataset"
data_cfg="configs/local/$voice-data-$version.yaml"
mkdir -p configs/local
bash scripts/voice_data/separate/run.sh \
  --input-dir "data/raw/references/$voice/sources" --pattern '*/original.wav' \
  --output-dir "$recordings" --exclude-ids ref01 --gpu 0
```

检查 `manifest.json` 并试听各录音的 `<id>/lead.wav`。按整段录音划分数据，同一首歌的不同副本应放在同一组。保留 `val01` 用于验证、`test01` 用于测试，其余入选录音用于训练。以下各 `create_config/run.sh` 均可加 `--plan`，写入前检查输入并预览 YAML。新实验应使用新的配置、数据集、运行和导出路径。

剔除对唱、削波、混响过重或伴奏残留明显的录音。恢复同一批分离任务可加 `--resume`，若更换录音范围请使用新输出目录。训练数据来自目标歌手的录音，04 人声供评估窗口使用。

**RVC、so-vits-svc、Fish 和 Seed-VC LoRA** 可共用一份切片数据。有匹配的划分清单和 WAV 时可跳过此步。**Seed-VC 全量微调**直接使用分离后的录音，跳至第 3 节。

```bash
bash scripts/voice_data/create_config/run.sh \
  --voice-id "$voice" --version "$version" --recordings-dir "$recordings" \
  --source-run "$song" --validation-ids val01 --test-ids test01 \
  --segment-seconds 8 --dataset-dir "$dataset" --output "$data_cfg"
bash "$vc/finetuned/training/00_prepare/run.sh" \
  --config "$data_cfg" --run "runs/voice_data/$voice-$version"
```

共用准备步骤生成 `manifest.json` 以及 `train/`、`validation/`、`test/` 切片。`dataset_preparation_only` 配置仅用于这一步，各模型训练时需要独立的 YAML。

## 3. 生成一个训练配置

选择下列一个命令块，在同一终端接着执行第 4 节。把 `36:12 156:12` 替换成 04 中两个有演唱、互不重叠的窗口，格式为 `起点:时长`，单位为秒。示例要求音频至少 168 秒。训练步数仅作实验起点。

### RVC、so-vits-svc 或 Fish Diffusion

将 `backend` 设为 `rvc`、`so_vits_svc` 或 `fish_diffusion`。RVC 和 SVC 默认训练 4000 步，Fish 默认 5000 步，其中预热 1000 步。GPU 不支持 BF16 时，Fish 可加 `--precision float32`。各模型的派生数据分别写入 `data/voice_datasets/`。

```bash
backend=rvc
cfg="configs/local/$voice-$backend-$version.yaml"
bash "$vc/$backend/training/create_config/run.sh" \
  --voice-id "$voice" --version "$version" --source-dataset "$dataset" \
  --source-run "$song" --validation-windows 36:12 156:12 --gpu 0 --output "$cfg"
```

- **Fish** 也能直接从分离好的录音开始。跳过共用切片，把 `--source-dataset "$dataset"` 换成 `--recordings-dir "$recordings" --validation-ids val01 val02 --test-ids test01 test02`。验证和测试各准备两份独立录音，以便检查跨录音重建效果。
- **so-vits-svc** 的配置生成器默认采用 `--peak-policy attenuate_if_needed`。创建 16 位副本时，训练器会对峰值达到或超过满幅的音频进行衰减，原录音保持不变。

### Seed-VC 全量微调

该训练入口会自行切片。若第 2 节已生成共用数据集，请另指定新的 `--dataset-dir`。

```bash
backend=finetuned
cfg="configs/local/$voice-$backend-$version.yaml"
bash "$vc/$backend/training/create_config/run.sh" \
  --voice-id "$voice" --version "$version" --recordings-dir "$recordings" \
  --source-run "$song" --validation-ids val01 --test-ids test01 \
  --validation-windows 36:12 156:12 --max-steps 1000 --gpu 0 --output "$cfg"
```

### Seed-VC LoRA

使用 00 实际生成的 44.1 kHz 单声道参考，时长 1–25 秒。以下命令读取当前有效的阶段产物。参考录音组需与三个数据集隔离。可加 `--full-profile` 与同音色的全量微调模型对照。

```bash
backend=lora
cfg="configs/local/$voice-$backend-$version.yaml"
reference=$(envs/base/bin/python - "$song" <<'PY'
from pathlib import Path
import sys
from music_cover.common.paths import read_run_state
from music_cover.common.voice_config import stage_artifacts
state = read_run_state(Path(sys.argv[1]).resolve())
print(stage_artifacts(state, "00_prepare", ["reference"])["reference"])
PY
)
bash "$vc/$backend/training/create_config/run.sh" \
  --voice-id "$voice" --version "$version" --dataset-dir "$dataset" \
  --reference "$reference" --reference-group "$voice:ref01" \
  --source-run "$song" --validation-windows 36:12 156:12 \
  --rank 16 --alpha 16 --max-steps 1000 --save-every 250 --gpu 0 --output "$cfg"
```

## 4. 训练、验证和导出

同一模型的各步共用同一个配置和训练目录。以下编号属于模型训练，与歌曲流程分别编号。任一步失败，循环即停止。

```bash
train="$vc/$backend/training"
run="runs/voice_training/$voice-$backend-$version"
(
case "$backend" in
  rvc) stages=(00_prepare 01_features 02_train 03_index 04_validate 05_export) ;;
  fish_diffusion) stages=(00_prepare 01_features 02_train 03_validate 04_export) ;;
  so_vits_svc|finetuned|lora) stages=(00_prepare 01_train 02_validate 03_export) ;;
esac
for stage in "${stages[@]}"; do
  bash "$train/$stage/run.sh" --config "$cfg" --run "$run" || exit 1
done
)
```

在训练记录 `$run/state.json` 查找有效运行，检查验证步骤的 `artifacts/validation.json` 和试听文件。导出目录见开头表格。完整保留 `voice.json`、权重、配置、验证报告以及相应索引或适配器。报告若标为 `quality_review_required`，请先试听再使用。下一步见[用训练好的音色换声](backends_CN.md#用训练好的音色换声)。

| 模型 | 复核要点 |
|---|---|
| RVC | 仅用训练集构建索引。验证默认使用配置中最终步的 `model_*.pth`，可用 `--checkpoint` 指定其他步数。恢复训练使用 `step_*.pth`。同时保留 `added.index` 和 `index_manifest.json`。 |
| so-vits-svc | 00 提取特征。02 可多次传入 `--checkpoint`，省略时使用最新步。导出要求验证集上的选择记录。 |
| Fish | 验证时需使用匹配的特征。测试报告不能用于导出。若最后一次运行使用测试集，需再执行一次验证。 |
| Seed-VC | 全量微调导出选中的网络，LoRA 导出绑定底模和参考的适配器。如需独立测试 LoRA，请在验证后、导出前再次执行 `02_validate`，加 `--evaluation-split test`，复用已选中的适配器。 |

续训时单独执行训练步骤，加 `--resume --max-steps 8000`，其中 8000 是新的**累计步数**。保留原代码、训练标识、数据和含优化器状态的检查点。续训后重新验证，导出时用新版本目录保留已有成果。

### 导入已有 Seed-VC LoRA 实验

先执行 `00_prepare`，再以 `01_train` 加 `--import-run <目录>` 导入已有实验。目录需包含 `adapter.pth`、`training.json`、`training_audit.json` 和 `inputs.json`，且与底模、数据和参考一致。核对 `training_performed: false` 后，执行验证和导出。导入与 `--resume` 互斥，导出的适配器也不含续训所需的优化器状态。

### so-vits-svc 全量切片训练

此可选路径从已有的全量训练数据集开始。在训练 YAML 和源 `manifest.json` 中同时指定 `split_policy: train_only`。每条切片标记 `split: train`，填写分组和路径，音频哈希不得重复。保留匹配的 `voice_id` 和 `reference_sha256`。字段见[加载器](../src/music_cover/svc_training.py)和[测试样例](../tests/test_svc_train_only.py)。常规配置生成器要求有留出数据。请单独准备 YAML，仅运行 `00_prepare` 和 `01_train`，另行试听选择检查点。这种划分不支持自动留出验证和标准音色包导出。
