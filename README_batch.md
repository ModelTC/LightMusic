# Batch voice conversion

**English** · [简体中文](README_batch_CN.md) · [Home](README.md) · [Workflow diagram](docs/30_pure_cover.md)

Run on a [configured Linux / CUDA host](docs/setup.md) with RVC, so-vits-svc or YingMusic-SVC. The batch script keeps the arrangement and skips lyrics, score transcription and generation. It writes 48 kHz stereo MP3 files at 320 kbps.

## Try one directory

Run from the repository root. Replace the model path with a trusted LightMusic inference checkpoint and its matching files. `--dry_run` checks discovery, paths and settings. Remove it to convert.

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals \
  --output_dir outputs/voice_conversion --backend rvc \
  --model_path models/voices/lead/model.pth --gpu 0 --dry_run
```

The script scans subdirectories and keeps their structure. It accepts MP3, WAV, FLAC, M4A, AAC, OGG, Opus, AIFF and WMA. Hidden files and input symlinks are skipped. Rename files such as `song.wav` and `song.mp3` in the same folder to avoid a collision.

[configs/batch_voice.json](configs/batch_voice.json) provides example paths. Copy it to `configs/local/batch.json` and set your own checkpoint and range reference paths. The script automatically uses this private copy when present. An explicit `--defaults FILE` takes precedence. JSON paths start at the repository root. CLI paths start in the current directory.

| Backend | Required files and overrides |
|---|---|
| `--backend rvc` | RVC v2 48 kHz checkpoint, matching JSON and `added.index` or a same-stem `.index`. Use `--rvc_config` and `--index_path` to specify files, or `--no_index` to disable retrieval. |
| `--backend svc` | so-vits-svc 4.1 checkpoint and matching JSON. Use `--svc_config` to select it. For multiple speakers set `--speaker`. |
| `--backend yingmusic_svc` | Install the official assets and provide a 1–25 second, 44.1 kHz mono voice sample with `--yingmusic-reference`. |
| `--backend both` | Supply `--rvc_model` and `--svc_model`. Separation runs once. Results go to `01_RVC/` and `02_so-vits-svc/`. |

For RVC and so-vits-svc, the script looks for `model_config.json` or `config.json` beside the checkpoint. If it is in `checkpoints/` or `weights/`, the parent directory is searched too. The same lookup applies to the RVC index.

## YingMusic-SVC LoRA and zero-shot

This example applies a [trained LoRA adapter](docs/yingmusic_lora.md) to the combined vocals in the original key. It saves the mixed MP3s and the converted dry WAVs separately.

```bash
python3 batch_voice_convert.py --input-dir data/batch/originals \
  --output-dir outputs/voice_conversion/ying --audit_dir runs/yingmusic/dry \
  --backend yingmusic_svc --yingmusic-reference data/raw/references/lead/voice.wav \
  --yingmusic-adapter runs/yingmusic/lora/exports/step_002000/adapter.pt \
  --vocal-mode both --both-strategy joint --transpose 0 --gpu 0
```

For the merged export, replace the adapter option with `--model-path runs/yingmusic/lora/exports/step_002000/model.pt`. The two flags are mutually exclusive. For zero-shot, omit both flags. Keep the same `--yingmusic-reference` and use separate output and audit directories for each comparison. `--range-reference` only controls automatic transposition.

With `--both-strategy separate`, you can assign a second merged LoRA export via `--backing-model`. Both parts share the voice sample. The per-song `.lm/` report records reference and weight hashes, the training step and any tail padding or trimming up to 1,024 samples.

## Two voices and automatic key

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals --output_dir outputs/duet \
  --backend rvc --model_path models/voices/lead/model.pth \
  --vocal-mode both --both-strategy separate --backing-model models/voices/backing/model.pth \
  --transpose auto --range-reference data/raw/references/lead/range.wav
```

- `--vocal-mode both` chooses both vocal parts. The default `--both-strategy joint` converts combined vocals once. `separate` converts each part independently. `--vocal-mode lead` or `--vocal-mode backing` replaces one part. All split modes require LeadDuo.
- Independent backing settings require one backend. The second checkpoint has its own companion files. Use `--backing-config`, `--backing-index` (RVC) or `--backing-speaker` (SVC). For two speakers within one SVC model set both speaker names.
- `--transpose 0` keeps the key. Fixed shifts accept −12 to +12 semitones. For `auto`, RMVPE compares the total vocal range with the supplied reference. Batch mode applies the recommendation even for low-confidence speech, falling back to zero if there is no recommendation. The [single-song launcher](USAGE.md) may keep the key at low confidence. All stems use one shift. Automatic and nonzero shifts require Rubber Band R3 and FFmpeg with `rubberband`.

## Resume and inspect

Keep `.lm/` beside the outputs. Matching job and MP3 hashes let reruns skip completed songs. A different result at the same path requires a new output directory or explicit `--overwrite`. Check `conversion_*.tsv` and `.lm/*.error.json` on failure. The batch exits with a nonzero code if any song fails.

Use `--audit_dir` to keep converted vocals or `--cache_dir` to keep separation results. Both directories must be outside the input tree. To run in two passes, keep routing and cache options identical.

```bash
python3 batch_voice_convert.py --input_dir data/batch/originals --stage separate --cache_dir cache/stems
python3 batch_voice_convert.py --input_dir data/batch/originals --stage convert --cache_dir cache/stems \
  --backend both --rvc_model models/voices/lead/model.pth --svc_model models/voices/svc/G.pth \
  --output_dir outputs/compare
```

To split a fixed file list across GPUs, use `--gpu 0 --shard 1/2` and `--gpu 1 --shard 2/2`. Avoid concurrent writes to the same output.

## Optional SSH client

Use Python 3.9+, SSH and rsync on macOS or Linux. The GPU host also needs rsync. Input and output directories are local. The client forwards YingMusic reference and weight options. Use server paths for the repository, job directory, model, voice sample and LoRA export. To keep dry WAVs, run `batch_voice_convert.py` with `--audit_dir` directly on the server.

```bash
python3 batch_remote.py --host user@gpu-host --port 22 --repo /srv/LightMusic \
  --remote_dir /srv/jobs/cover --input_dir ./originals --output_dir ./converted \
  --backend rvc --model_path /srv/voices/lead/model.pth
```

The client uploads the selected audio, runs the server script and verifies downloaded MP3 hashes after success. Remote inputs and results persist for retries. `--overwrite` affects both hosts.
