# YingMusic-SVC LoRA

**English** · [简体中文](yingmusic_lora_CN.md) · [Backends](backends.md) · [Batch conversion](../README_batch.md)

Adapt the pinned YingMusic-SVC base to one voice. Every training clip serves as a target. At inference, a short reference still conditions the voice. Already have an export? Start at [conversion](#convert-a-song).

## Set up

Use the [Linux CUDA environment](setup.md) and run from the repository root in Bash. Install the pinned assets once. Feature extraction, training and inference use local files.

```bash
source scripts/environment.sh
git submodule update --init third_party/YingMusic-SVC
envs/base/bin/python scripts/setup/download_yingmusic_svc.py
```

## Prepare features

Place at least two distinct, clean, voiced WAV or FLAC clips of the same speaker in `data/voice/clips/` or its subdirectories. Use 1–25 seconds per clip and include several 6–10 second clips for prompts. Each target needs a different prompt that fits with it in the 30-second context. Supply already cut clips without accompaniment. The extractor reads only audio and needs no transcripts.

```bash
run=runs/yingmusic
python prepare_yingmusic.py --input data/voice/clips --output "$run/features"
python train_yingmusic.py --dataset "$run/features" --output "$run/lora" --plan
```

The extractor downmixes and resamples to 44.1 kHz. It writes `00_manifest/train.jsonl` and `02_features/*.npz` with mel spectra, Whisper features, RMVPE pitch and CAMPPlus speaker embeddings. Choose an empty output outside the input tree. `--plan` checks the manifest and settings on CPU. Training verifies each feature file as it loads.

## Train and resume

```bash
python train_yingmusic.py --dataset "$run/features" --output "$run/lora"
```

The [default configuration](../configs/yingmusic_train/lora.yaml) runs 2,000 optimizer updates with BF16, rank 8, alpha 16 and a learning rate of 0.0001. It trains the `wqkv` and `wo` projections in 17 attention blocks through LoRA. Base weights stay frozen. Each update uses 2 pairs × 8 accumulation steps per GPU. Use `--precision fp32` on GPUs without BF16. To use two GPUs, replace `python train_yingmusic.py` with `torchrun --standalone --nproc-per-node=2 train_yingmusic.py`.

Use a new run directory for each experiment. Read `metrics.jsonl` for loss and gradient norms and `latest.json` for export paths. Every 500 updates and at the final step, the trainer saves both `adapter.pt` and the larger merged `model.pt` in `exports/step_NNNNNN/`. Keep `resume.pt` for training recovery.

```bash
python train_yingmusic.py --dataset "$run/features" --output "$run/lora" --resume --steps 3000
```

`--steps` is the total update count. Resume with the same data, base, GPU count and training settings. You may also adjust `--save-every` and `--workers`.

## Convert a song

Copy [the song template](../configs/examples/cover_original.yaml) to `configs/local/song.yaml` and set `request.song` and `request.reference`. Choose a clean 1–25 second reference window. This example converts combined vocals in the original key. The same stage 05 options work with [a new arrangement](31_style_cover.md).

```bash
weights=runs/yingmusic/lora/exports/step_002000
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/ying_cover \
  --voice-backend yingmusic_svc --voice-mode lora --voice-profile "$weights/adapter.pt" \
  --transpose 0 --vocal-mode both --both-strategy joint --until 06_mix
```

`--voice-profile` accepts either export. The pinned base is required for both. Check `conversion.json` for `mode`, `step` and weight hashes. Listen to `converted.wav` at stage 05 and `final.mp3` at stage 06. For a zero-shot comparison, use a fresh run with `--voice-mode zero_shot` and omit `--voice-profile`. Both modes use 100 diffusion steps, CFG 0.7 and no additional pitch shift.

## Convert a folder

Use a 44.1 kHz mono WAV reference of 1–25 seconds. This example loads the merged export and retains dry vocals alongside the output collection.

```bash
python batch_voice_convert.py --backend yingmusic_svc --input-dir data/batch/originals \
  --output-dir outputs/voice_conversion/ying --audit_dir runs/yingmusic/dry \
  --yingmusic-reference data/voice/reference.wav --model-path "$weights/model.pt" \
  --transpose 0 --vocal-mode both --both-strategy joint
```

For the smaller export, replace `--model-path "$weights/model.pt"` with `--yingmusic-adapter "$weights/adapter.pt"`. Omit both options for zero-shot. See [batch routing and reports](../README_batch.md).
