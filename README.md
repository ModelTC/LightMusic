# LightMusic

**English** · [简体中文](README_CN.md)

LightMusic converts singing voices, with or without a new arrangement. Choose a workflow, then decide which voices to change.

| Goal | Entry point | Guide |
|---|---|---|
| Keep the original performance and accompaniment | `--arrangement original` | [Voice-only workflow and diagram](docs/30_pure_cover.md) |
| Generate a new arrangement with YuE2 and change its vocals | `--arrangement generated` | [Restyling workflow and diagram](docs/31_style_cover.md) |
| Convert a folder with RVC, so-vits-svc or YingMusic-SVC without lyrics | `batch_voice_convert.py` | [Batch conversion on CUDA](README_batch.md) |

## First song

Follow [setup and model downloads](docs/setup.md) for your platform. Run the commands below from a **configured checkout**. The original-arrangement example uses Seed-VC V1 in zero-shot mode. Supply a song and a clean recording with at least ten seconds of the target voice. Lyrics are optional for this workflow.

```bash
bash scripts/run_baseline.sh --arrangement original \
  --song data/raw/songs/my_song.mp3 \
  --reference data/raw/references/my_voice/reference.wav --reference-duration 10 \
  --transpose 0 --until 06_mix --run runs/first_cover
```

On Linux, CUDA device 0 is the default. On Apple Silicon, append `--device mps`. Native Mac voice conversion supports Seed-VC V1 and YingMusic-SVC in zero-shot mode.

Play `runs/first_cover/stages/06_mix/attempt_001/artifacts/final.mp3`. To also evaluate and package this mix, run the following on the same machine.

```bash
bash scripts/run_baseline.sh --run runs/first_cover --from 10_evaluation --no-review
```

The checked mix is now in `runs/first_cover/deliverables/`. For stems, a final score and MIDI, use `--from 07_stem_separation --review` instead of `--from 10_evaluation --no-review`.

## Try another take

Use a fresh `--run` path for comparisons. New tasks convert the combined vocals in one pass and keep the original key unless configured otherwise.

- **Lead only** or **backing only** — use `--vocal-mode lead` or `--vocal-mode backing`.
- **Two voices** — use `--vocal-mode both --both-strategy separate` and supply `--backing-reference` for a second zero-shot voice. Trained voices use exported profiles.
- **Automatic key** — use `--transpose auto` with a singing range reference configured as described in [Usage](USAGE.md). Check `applied_semitones` in stage 02.
- **[YingMusic-SVC LoRA](docs/yingmusic_lora.md)** — prepare clean clips, train an adapter and use it for a song or folder on CUDA.

See [Usage](USAGE.md) for templates, seven backends, pitch settings and recovery. See [training](docs/training.md) for exported voices and the [documentation index](docs/README.md) for more guides.
