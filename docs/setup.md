# Set up LightMusic

**English** · [简体中文](setup_CN.md) · [Guides](README.md) · [First song](../README.md) · [Voice backends](backends.md)

**Already deployed?** Start with [preflight](#check-the-installation). For a fresh install, clone the repository and follow **one** platform section. After cloning, run the remaining commands in Bash from the project root. Git supplies code and asset manifests. You will also need local Python environments, model files and audio tools.

```bash
git clone https://github.com/ModelTC/LightMusic.git
cd LightMusic
```

## Linux with NVIDIA CUDA

Provision the following Python 3.11 environments at their final paths. The [environment snapshot](../configs/environments.lock.json) records the tested deployment. Each interpreter lives at `envs/<name>/bin/python`. The [runtime resolver](../src/music_cover/common/resources.py) selects interpreters per operation.

| Environment | Use | Version notes from the snapshot |
|---|---|---|
| `control` | Pipeline controller, audio I/O and mixing | NumPy 2.2.6, SciPy, SoundFile, PyYAML |
| `sheetsage2` | Source and final score, 01 and 08 | NumPy 1.24.3, Transformers 4.45.2 |
| `base` | Separation, F0, YuE2, conversion, training and voice metrics | NumPy 2.2.6, Transformers 4.57.3, audio-separator 0.30.2, yue2-infer 0.1.6 |
| `separator` | Stem review, MIDI, evaluation and packaging | NumPy 1.26.4, [review extras](../configs/review-requirements.txt), ONNX Runtime |

The H100 deployment uses PyTorch and TorchAudio 2.8.0 with CUDA 12.8. Match the driver, PyTorch wheels and native extensions such as FlashAttention to your target. The [base requirements](../configs/requirements-h100-base.txt) and [constraints](../configs/constraints-h100.txt) cover part of this installation. Linux has no complete clean-machine installer. Rebuild at the target prefix. `configs/*.installed.txt` are environment fingerprints and can contain machine-local wheel paths. Keep these files out of `pip install -r`.

For a fresh deployment with the default Seed-VC backend, initialize the pinned code and install the project's V1 patch. In an existing checkout inspect `git submodule status` and run the patch check first. Preserve any unrelated local edits.

```bash
git submodule update --init third_party/YuE third_party/seed-vc
python3 scripts/setup/apply_seed_vc_lora.py
python3 scripts/setup/apply_seed_vc_lora.py --check
source scripts/environment.sh
nvidia-smi
envs/base/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

Linux YingMusic also imports `torchaudio.sox_effects`. Check that import in `base` before changing the shared environment. See [backend setup](backends.md) for the other submodules and exact weight sets.

## Apple Silicon with MPS

Use native arm64 macOS, Git, `uv`, FFmpeg and FFprobe. If installing audio tools with Homebrew, `ffmpeg-full` and `rubberband` also cover original-arrangement pitch changes.

```bash
brew install uv ffmpeg-full rubberband
export PATH="$(brew --prefix ffmpeg-full)/bin:$(brew --prefix rubberband)/bin:$PATH"
bash scripts/setup/macos.sh
```

The [installer](../scripts/setup/macos.sh) uses [per-environment locks](../configs/macos/) for `control`, `sheetsage2`, `yue2-torch215`, `separator-torch215`, `seed-vc-torch215`, `review` and `voice-metrics`. Keep `envs/` project-owned. It synchronizes project-owned environments and only checks individual symlinked environments. Run `bash scripts/setup/macos.sh --help` for a subset. After updating pinned submodule revisions or patches, rerun `envs/control/bin/python scripts/setup/prepare_macos_runtime.py` to rebuild the isolated model sources under `envs/mps-optimized`.

Use `--device mps` and omit `--gpu`. Stage 05 supports Seed-VC V1 and YingMusic-SVC in `zero_shot` mode. To add YingMusic to the default installation, run the two commands below. Stage 09 uses ONNX Runtime on CPU.

```bash
bash scripts/setup/macos.sh yingmusic
envs/control/bin/python scripts/setup/download_yingmusic_svc.py
```

## Audio tools

Both platforms need FFmpeg with `libmp3lame` and FFprobe. The launcher prefers `envs/audio-tools/bin` when that folder contains executable `ffmpeg` and `rubberband`. Check which tools the task will see.

```bash
source scripts/environment.sh
command -v ffmpeg ffprobe
ffmpeg -hide_banner -encoders | grep libmp3lame
```

Original-arrangement covers with a nonzero shift also need the Rubber Band R3 CLI with formant preservation and centre focus, plus FFmpeg's `rubberband` filter. Stage 02 uses the ABC helper from `third_party/YuE` when transposing scores.

```bash
rubberband -h 2>&1 | grep -E 'centre-focus|formant|-3'
ffmpeg -hide_banner -filters | grep rubberband
```

## Models and asset locks

Choose assets by stage. The paths below are under `models/`. Keep the companion configuration, tokenizer, source and vocoder files when moving a model.

| Stage | Files or directories | Version record |
|---|---|---|
| 01/08 scoring, 03 arrangement | `SheetSage2/`, `MERT-v2-FullSong/`, `YuE2-3B/`, `YuE2-Vae/` | [Generation revisions](../configs/generation_models.lock.json) |
| 02/04 voice and accompaniment | `separation/model_bs_roformer_ep_317_sdr_12.9755.ckpt` and matching YAML | [BS-RoFormer](../configs/separation_model.lock.json) |
| 04 separate lead and backing | `LeadDuo/`, anvuew and Frazer weights with MSST code | [LeadDuo checksums](../configs/lead_duo.lock.json) |
| 02/05/10 pitch and Seed-VC | `RMVPE/`, `Seed-VC/`, `Whisper-small/`, `BigVGAN/`, `CAMPPlus/` | [Voice revisions](../configs/voice_models.lock.json) |
| 07/09 review | `review/demucs/`, `review/basic_pitch.onnx` | [Review checksums](../configs/review_models.lock.json) |
| 05 trained voices, optional 10 voice check | SpeechBrain ECAPA and shared `RMVPE/rmvpe.pt` | [Evaluation assets](../configs/voice_training_assets.lock.json) |

The following downloads cover both workflows with Seed-VC. The first three downloaders rewrite their lock files. The voice downloader also regenerates `seed_svc.local.yml`. Save the originals first. Omit LeadDuo for joint conversion if you do not need to prepare training data. Use the project’s Whisper-small even though the Seed-VC filename includes `whisper_base`.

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

Investigate any change in the recorded model and YAML hashes. The first separator's YAML URL follows a branch, and the downloader computes its new checksum locally. A repository revision alone identifies a snapshot. Compare file hashes against a trusted record such as the [captured asset manifest](../configs/local_assets.lock.json) when available.

For review with stages 07–09, run the command for your platform. `--locked` checks Demucs and the Basic Pitch ONNX file against the existing lock. For trained voices or `modules.10_evaluation.voice_check: true`, also install evaluation assets. Follow [training](training.md) for singer profiles and the extra training checkpoints. Keep each backend's RMVPE file in its own directory.

```bash
# CUDA
envs/separator/bin/python scripts/setup/setup_review_assets.py --locked
# MPS
envs/review/bin/python scripts/setup/setup_review_assets.py --locked
```

Install evaluation assets on either platform if needed.

```bash
envs/control/bin/python scripts/setup/setup_voice_training.py --scope evaluation
```

## Check the installation

For your own task, follow [Usage](../USAGE.md) to prepare `configs/local/my_cover.yaml`. Set `device` below to `cuda` or `mps`. Keep device, model, routing and stage range identical between the plan, preflight and actual run. For an offline deployment, do one real conversion before disconnecting to populate any extra separator metadata caches.

```bash
device=cuda
bash scripts/run_baseline.sh --device "$device" --config configs/local/my_cover.yaml --until 06 --plan
bash scripts/run_baseline.sh --device "$device" --config configs/local/my_cover.yaml --until 06 --preflight
```

A plan lists dependencies. Preflight checks selected tools, files and imports. For a real end-to-end test with a new arrangement and review, the optional demo fetches a public song and speech clip and writes `configs/demo.json` and `data/demo_sources.json`. Use a fresh run directory.

```bash
envs/control/bin/python scripts/setup/prepare_demo.py
bash scripts/run_baseline.sh --device "$device" --demo --preflight
bash scripts/run_baseline.sh --device "$device" --demo --run runs/first_demo
```

Listen to `runs/first_demo/deliverables/final.mp3`. For a failed stage, read the current attempt in `stage_state.json`, then `command.json`, `process.log` and `failure.json`. MPS workers also record device and memory in `runtime-<operation>.json`. For stage 03 the default memory budgets are 64 GiB on CUDA and 16 GiB on MPS. Adjust `--memory-budget-gib` to your device and song length.

To record a separate snapshot, use `envs/control/bin/python scripts/setup/capture_environment.py --output-dir cache/environment_snapshot --skip-assets`. On Linux this expects all four environments and the YuE, Seed-VC, RVC and so-vits-svc submodules. Omitting `--output-dir` on Linux updates tracked files in `configs/` and can invalidate cached stages.
