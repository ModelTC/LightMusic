# Train and export a voice

**English** · [简体中文](training_CN.md) · [Guides](README.md) · [Choose a backend](backends.md)

**For [YingMusic-SVC LoRA](yingmusic_lora.md)**, start with clean clips and use its feature extractor, trainer and export instructions. The workflows below use `voice.json` bundles.

Training runs separately from the song pipeline. If you already have a `voice.json` bundle or only a short reference, go straight to [conversion](backends.md). The training scripts below use the [CUDA environment](setup.md). Run the commands from the project root in Bash.

| Goal | Training folder under `scripts/05_voice_conversion/` | Export under `models/voices/<voice_id>/` |
|---|---|---|
| RVC v2 with a retrieval index | `rvc/training` | `rvc/<version>/` |
| so-vits-svc 4.1 | `so_vits_svc/training` | `so_vits_svc/<version>/` |
| Fish Diffusion | `fish_diffusion/training` | `fish_diffusion/<version>/` |
| Seed-VC V1 full fine-tuning | `finetuned/training` | `seed_vc/<version>/` |
| Seed-VC V1 LoRA adapter | `lora/training` | `seed_vc_lora/<version>/` |

## 1. Set up the selected trainer

First install the shared song and separation models. Voice evaluation needs `models/RMVPE/rmvpe.pt` and ECAPA, even for a single candidate. Download its [locked assets](../configs/voice_training_assets.lock.json) once. Append `--check-only` to verify existing files.

```bash
source scripts/environment.sh
vc=scripts/05_voice_conversion
envs/base/bin/python scripts/setup/setup_voice_training.py --scope evaluation
```

Run only the block for your model. The RVC and SVC setup scripts verify files without `--download`. Their `--scope all` preflight includes separation and audio tools. Use `--scope training` if separation is complete. For inference with an existing RVC/SVC export, omit `--training` from setup and use `--scope inference` for preflight.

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

The downloader accepts `--cache-dir` for local weights. It fetches the pinned source and applies the [compatibility patch](../patches/fish_diffusion/base.patch). `--model-load` checks that the models load on the selected GPU.

**Seed-VC V1 and LoRA** require the F0-conditioned 44.1 kHz base from [the backend guide](backends.md). OpenVoiceV2, `se_db.pt` and ECAPA are included in the training and evaluation assets. Install the pinned LoRA patch on a fresh checkout. On a configured machine first check with `python3 scripts/setup/apply_seed_vc_lora.py --check`.

```bash
python3 scripts/setup/apply_seed_vc_lora.py
envs/base/bin/python scripts/setup/setup_voice_training.py --scope all
```

## 2. Prepare recordings and an evaluation song

Start with a [pure cover](30_pure_cover.md) or [style cover](31_style_cover.md). Use `--vocal-mode lead --until 04` for this evaluation song and omit backing-specific settings. Choose the target singer as the stage-00 reference and an audible lead for stage 04. Keep this song run available for validation. In the example below, the source directory contains `train01/original.wav`, `val01/original.wav`, `test01/original.wav` and `ref01/original.wav`. Substitute real IDs, add as many training recordings as needed and exclude the reference recording.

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

Inspect `manifest.json` and listen to each `<id>/lead.wav`. The split uses whole recordings. Keep alternate copies of a song in the same split. `val01` and `test01` are held out, and the remaining included recordings train the model. Every `create_config/run.sh` below accepts `--plan` to check inputs and print YAML before writing it. For a new experiment, choose fresh config, dataset, run and export paths.

Exclude duets, clipping, heavy reverb and audible accompaniment. To resume the same separation batch add `--resume`. For a different selection use a new output directory. Training audio comes from the target singer's recordings. Stage-04 vocals provide the performance for the evaluation windows.

**RVC, so-vits-svc, Fish and Seed-VC LoRA** can share a prepared dataset. Skip this block if you already have the matching split manifest and WAVs. For **full Seed-VC**, skip ahead to section 3 and use the recordings directly.

```bash
bash scripts/voice_data/create_config/run.sh \
  --voice-id "$voice" --version "$version" --recordings-dir "$recordings" \
  --source-run "$song" --validation-ids val01 --test-ids test01 \
  --segment-seconds 8 --dataset-dir "$dataset" --output "$data_cfg"
bash "$vc/finetuned/training/00_prepare/run.sh" \
  --config "$data_cfg" --run "runs/voice_data/$voice-$version"
```

The shared preparation step creates `manifest.json` and `train/`, `validation/`, `test/` clips. Its `dataset_preparation_only` config ends here. Each trainer needs its own YAML.

## 3. Create one training config

Choose a block below, then continue to section 4 in the same shell. Replace `36:12 156:12` with two non-overlapping vocal windows in stage 04, in `start:duration` seconds. The example needs at least 168 seconds of audio. The step counts are starting points for experiments.

### RVC, so-vits-svc or Fish Diffusion

Set `backend` to `rvc`, `so_vits_svc` or `fish_diffusion`. RVC and SVC default to 4,000 steps. Fish defaults to 5,000 with 1,000 warmup steps. If the GPU lacks BF16 support, add `--precision float32` for Fish. Each backend uses its own derived data under `data/voice_datasets/`.

```bash
backend=rvc
cfg="configs/local/$voice-$backend-$version.yaml"
bash "$vc/$backend/training/create_config/run.sh" \
  --voice-id "$voice" --version "$version" --source-dataset "$dataset" \
  --source-run "$song" --validation-windows 36:12 156:12 --gpu 0 --output "$cfg"
```

- **Fish** can also start directly from separated recordings. Skip shared clipping and replace `--source-dataset "$dataset"` with `--recordings-dir "$recordings" --validation-ids val01 val02 --test-ids test01 test02`. Prepare two distinct recordings per held-out split to enable cross-recording reconstruction checks.
- **so-vits-svc** defaults to `--peak-policy attenuate_if_needed` in this generator. The trainer attenuates peaks at or above full scale when creating the 16-bit copy. Source files remain unchanged.

### Seed-VC full fine-tuning

This trainer prepares its own clips. Choose a new `--dataset-dir` if you already created the shared dataset in section 2.

```bash
backend=finetuned
cfg="configs/local/$voice-$backend-$version.yaml"
bash "$vc/$backend/training/create_config/run.sh" \
  --voice-id "$voice" --version "$version" --recordings-dir "$recordings" \
  --source-run "$song" --validation-ids val01 --test-ids test01 \
  --validation-windows 36:12 156:12 --max-steps 1000 --gpu 0 --output "$cfg"
```

### Seed-VC LoRA

Use the exact 44.1 kHz mono reference from stage 00, lasting 1–25 seconds. The command below resolves the active attempt. Keep the reference group outside all three splits. `--full-profile` optionally adds a full fine-tune for comparison.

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

## 4. Train, validate and export

Use the same config and run for all steps of one model. The numbers below belong to the trainer. The song pipeline uses a different numbering scheme. The loop stops on the first failure.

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

Check the training state in `$run/state.json` for the active attempts and inspect their `artifacts/validation.json` and listening files. Use the export folder in the table above. Keep `voice.json`, weights, configs, validation report and any index or adapter together. If a report says `quality_review_required`, audition the model before using it. See [how to run a trained voice](backends.md#use-a-trained-voice).

| Model | What to check |
|---|---|
| RVC | Index only the training split. Validation uses `model_*.pth` at the configured final step unless given `--checkpoint`. Use `step_*.pth` for training recovery. Keep `added.index` and `index_manifest.json` together. |
| so-vits-svc | Step 00 extracts features. Step 02 accepts repeated `--checkpoint` options and otherwise uses the latest step. Export requires a validation selection. |
| Fish | Validate with the same feature set. A test report cannot authorize export. Repeat validation if test was the last attempt. |
| Seed-VC | Full fine-tuning exports the selected network. LoRA exports an adapter bound to the base and reference. For an independent LoRA test, repeat `02_validate` with `--evaluation-split test` after validation and before export to reuse the selected adapter. |

To continue training, rerun just the training step with `--resume --max-steps 8000`, where 8,000 is the new **total** step count. Retain the original code, training identity, data and optimizer checkpoint. Revalidate after continuing. Export into a new version directory to protect previous releases.

### Import an existing Seed-VC LoRA run

Run `00_prepare`, then use `01_train` with `--import-run <directory>` in place of normal training. The source must include `adapter.pth`, `training.json`, `training_audit.json` and `inputs.json` bound to the same base, data and reference. Check for `training_performed: false`, then validate and export. Import and `--resume` are mutually exclusive. The exported adapter lacks the optimizer state needed to resume.

### so-vits-svc with all clips in training

This optional path starts with an existing training-only dataset. Set `split_policy: train_only` in both the training YAML and source `manifest.json`. Set `split: train` on each clip. Supply the group, file path and a unique audio hash. Keep the matching `voice_id` and `reference_sha256`. See the [loader](../src/music_cover/svc_training.py) and [test fixture](../tests/test_svc_train_only.py) for the schema. The ordinary config generator expects held-out data. Use a separate YAML and run only `00_prepare` and `01_train`. Audition checkpoints separately. Automated held-out validation and profile export are unavailable for this split.
