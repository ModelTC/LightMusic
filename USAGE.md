# Single-song runs

**English** · [简体中文](USAGE_CN.md) · [Home](README.md) · [Batch conversion](README_batch.md)

## 1. Prepare the task

Start at the repository root after [setup](docs/setup.md). Pick **one** template.

| Template | Result | Diagram |
|---|---|---|
| [cover_original.yaml](configs/examples/cover_original.yaml) | Keep the accompaniment and timing. Starts in the original key. | [Voice only](docs/30_pure_cover.md) |
| [cover.yaml](configs/examples/cover.yaml) | Create a new YuE2 arrangement. Starts with automatic key selection. | [Restyle and convert](docs/31_style_cover.md) |

```bash
mkdir -p configs/local
cp -n configs/examples/cover_original.yaml configs/local/my_cover.yaml
```

Edit `configs/local/my_cover.yaml`. Relative paths in the task resolve from the repository root. The launcher loads the project environment.

- Set `request.song` and `request.reference` for both workflows, including runs with trained profiles.
- Choose a clean target voice. `reference_start` and `reference_duration` are seconds. Use a 1–25 second window inside the recording. Stage 00 crops the reference without separating vocals.
- **Original arrangement** (`original`). Omit `request.lyrics` or `--lyrics` to run without a lyrics file. Supply one to include lyrics in the review package. To clear a saved path when resuming a run, set `lyrics: null` under `request` or pass `--lyrics ""` and start at stage 00.
- **Generated arrangement** (`generated`). YuE2 requires `request.lyrics` and `request.style`. Describe rhythm, instruments and backing vocals in the style prompt, for example `upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies`.
- Use UTF-8 for any lyrics file you supply. Plain text with `[Verse]` and `[Chorus]` sections works well. In a timed LRC file, stage 00 keeps only timestamped lines.
- To change the MP3 bitrate from 192 to 320 kbps, set `modules.06_mix.mp3_bitrate_kbps` to `320`.

## 2. Check and run

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --plan
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --preflight
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --run runs/my_cover
```

`--plan` shows selected stages and dependencies. `--preflight` checks the selected resources. Input decoding and cache verification happen during execution. Use the same device and model options for all three commands.

| Device | Options |
|---|---|
| Linux / CUDA | Defaults to GPU 0. Use `--gpu 1` to select another GPU. |
| Apple Silicon / MPS | Append `--device mps`. Omit `--gpu`. If storing `device: mps` in YAML, remove the `gpu` key. Use Seed-VC V1 or YingMusic-SVC in `zero_shot` mode. |

For generated arrangements, `--memory-budget-gib` overrides the YuE2 budget. Without an override the defaults are 64 GiB for CUDA and 16 GiB for MPS. Budget values are planning inputs and do not guarantee a fit.

## 3. Choose vocals and key

| Conversion | CLI options | Vocal parts in the mix |
|---|---|---|
| Combined, default for new runs | `--vocal-mode both --both-strategy joint` | One converted track |
| Independent | `--vocal-mode both --both-strategy separate` | Two converted tracks |
| Lead only | `--vocal-mode lead` | Converted lead and retained backing |
| Backing only | `--vocal-mode backing` | Retained lead and converted backing |

All routes except `joint` require LeadDuo. For `separate`, both tracks share a backend, mode and key. They use the same voice unless you set `--backing-reference` for zero-shot or `--backing-voice-profile` for trained inference. The backing reference starts at zero and uses the task's requested duration. [Two-voice examples](docs/31_style_cover.md)

Choose `--transpose 0` to keep the key, `--transpose -3` for a fixed shift (−12 to +12 semitones), or `--transpose auto`. For `auto`, set `modules.02_pitch_adaptation.reference_kind` to `singing` for sung material. To estimate range from longer, clean singing clips, supply their paths in `range_references` under the same module. Otherwise stage 02 uses the cropped task reference.

The default search spans −6 to +6 semitones. Speech, insufficient voiced audio or weak agreement can leave the applied shift at zero. Check `recommended_semitones` and `applied_semitones` in `transposition.json`. The [batch entry](README_batch.md) uses a different policy.

## 4. Select a voice backend

Choose one `--voice-backend` and one `--voice-mode` for stage 05. Prepare the corresponding [model files](docs/backends.md) first.

| Backend | Modes | Voice input |
|---|---|---|
| `seed_vc` (V1) | `zero_shot`, `finetuned`, `lora` | Reference, plus a profile for trained modes |
| [`yingmusic_svc`](docs/yingmusic_lora.md) | `zero_shot`, `lora` | Reference plus `--voice-profile adapter.pt` or `model.pt` for LoRA on CUDA |
| `soulx_singer_svc`, `vevo2` (FM-only) | `zero_shot` | Reference |
| `rvc`, `so_vits_svc`, `fish_diffusion` | `finetuned` | Exported singer profile |

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/my_svc_cover --until 06_mix --voice-backend so_vits_svc \
  --voice-mode finetuned --voice-candidates 1 --voice-profile models/voices/lead/voice.json
```

This CUDA example requires a matching [exported profile](docs/training.md). so-vits-svc requires one candidate. For Seed-VC LoRA the task reference must match the profile reference unless you explicitly select `--voice-reference-policy profile`. `--steps` applies to Seed-VC. The other zero-shot backends use fixed presets.

## 5. Listen, resume or compare

The first mix is `runs/my_cover/stages/06_mix/attempt_001/artifacts/final.mp3`. Check `mix.json` for alignment, stem selection and review flags. After reruns, read `stage_state.json` for the current attempt. Check its `process.log` and `failure.json` if a stage failed.

```bash
bash scripts/run_baseline.sh --run runs/my_cover --status
bash scripts/run_baseline.sh --run runs/my_cover --from 07_stem_separation --review
```

The second command finishes the run with stems, score, MIDI, evaluation and local delivery. To skip stages 07–09, use `--from 10_evaluation --no-review`. Both templates initially disable 07–09. Open `runs/my_cover/deliverables/listen.html` or play `deliverables/final.mp3` inside the run.

- `--stage 05` runs a single stage and requires valid earlier results. `--force` creates new attempts for the selected stages. If you changed the routing or key, rerun the launcher without `--from` to refresh affected stages.
- To compare models on the same arrangement and reference, fork the verified results through 04. Keep the source run. When changing the main reference, start a new run at 00.

```bash
bash scripts/05_voice_conversion/fork_run.sh --source-run runs/my_cover --run runs/compare
bash scripts/run_baseline.sh --run runs/compare --from 05 --until 06 \
  --voice-backend yingmusic_svc --voice-mode zero_shot
```
