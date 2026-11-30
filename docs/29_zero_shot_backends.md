# Zero-shot singing voice conversion

LightMusic offers four reference-conditioned backends at stage 05. They consume
the same stage-04 lead and stage-00 reference. Backing vocals and instruments go
to stage 06 without voice conversion. All four use `envs/base`, one candidate and
an explicit seed. No voice training or `voice_profile` is required.

## Presets and compatibility

| Backend | CLI value | Steps | CFG | Native output | Compatibility in this project |
|---|---|---:|---:|---|---|
| Seed-VC V1 | `seed_vc` | 30 default, configurable | 0.7 | 44.1 kHz mono | Existing V1 runtime; F0-conditioned singing checkpoint |
| YingMusic-SVC | `yingmusic_svc` | 100 fixed | 0.7 | 44.1 kHz mono | Official network and checkpoint; shared base dependencies; local asset resolution |
| SoulX-Singer-SVC | `soulx_singer_svc` | 32 fixed | 3.0 | 24 kHz mono | Process-local Transformers attention adapter; complete F0 timeline and bounded Whisper context |
| Vevo2 FM-only | `vevo2` | 32 fixed | 1.0, rescale 0.75 | 24 kHz mono | Scoped optional dependencies/import patches; official OldLlamaAttention; 24-second overlapping windows |

The generic `request.steps` / `--steps` setting affects Seed-VC only. Stage 05
applies zero semitone shift and disables automatic pitch adjustment. To keep the
source key throughout the pipeline, set `request.transpose: 0`; otherwise 02/04
may have already transposed the source before 05.

Select a 1–25 second reference window in stage 00. New adapters reject overlong
references rather than silently taking a different window. Do not substitute
Whisper-small, Whisper-base and OpenAI Whisper medium for one another: each
backend's lock identifies the encoder it was trained to use. SoulX uses its SVC
checkpoint; Vevo2 uses FM-only conversion, without the AR generation route.

## Prepare a selected backend

Run from the project root after provisioning the [existing environments](03-environment.md).
These commands prepare assets; they do not create a new environment or run a song.

```bash
source scripts/environment.sh

# YingMusic-SVC
git submodule update --init third_party/YingMusic-SVC
envs/base/bin/python scripts/setup/download_yingmusic_svc.py

# SoulX-Singer-SVC
git submodule update --init third_party/SoulX-Singer
envs/base/bin/python scripts/setup/download_soulx_singer_svc.py

# Vevo2 FM-only
git submodule update --init third_party/Amphion
envs/base/bin/python scripts/setup/download_vevo2.py
```

Run only the block for the route you need. Seed-VC's established asset and native
LoRA-patch setup is documented in the [asset guide](../skill/references/weights.md).
The three new downloaders use checked-in asset locks and reject mismatched files.
Do not use `git submodule update --remote` or install each upstream repository's
entire requirements file into the shared environment.

YingMusic and SoulX reuse the installed base dependencies. Vevo2 installs three
pinned optional packages under `third_party/vevo2_runtime`; its process validates
the installation manifest and loads that directory explicitly. It does not add
the directory to the general Shell environment. Torch/Torchaudio 2.8.0 and
Transformers 4.57.3 remain unchanged in the validated deployment. See the
[YingMusic](26_yingmusic_svc.md), [SoulX](27_soulx_singer_svc.md) and
[Vevo2](28_vevo2_svc.md) guides for the exact patches and tensor-loading checks.

## Run a new song

```bash
mkdir -p configs/local
cp -n configs/examples/cover_original.yaml configs/local/my_cover.yaml
# Supply real song, lyrics and reference paths; choose a valid reference window.
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --voice-backend vevo2 --voice-mode zero_shot --until 06_mix --plan
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --voice-backend vevo2 --voice-mode zero_shot --until 06_mix --preflight
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/my_cover_vevo2 --voice-backend vevo2 --voice-mode zero_shot \
  --until 06_mix --gpu 0
```

The template retains the original arrangement and key. `cover.yaml` selects the
YuE2 generation workflow instead. Lyrics are required by the shared controller
in both modes, even though these stage-05 models do not consume a lyrics file.
`--plan` is a static plan, `--preflight` checks dependencies, and the last command
runs the actual pipeline. Neither of the first two establishes inference success.

## Compare backends on the same arrangement

```bash
bash scripts/05_voice_conversion/fork_run.sh \
  --source-run runs/source_song --run runs/source_song_vevo2
bash scripts/05_voice_conversion/vevo2/run.sh \
  --run runs/source_song_vevo2 --gpu 0 --preflight
bash scripts/run_baseline.sh --run runs/source_song_vevo2 --from 05_voice_conversion \
  --voice-backend vevo2 --voice-mode zero_shot --no-review --gpu 0
```

The source must have valid completed 00–04 artifacts for its arrangement mode.
The fork references and verifies those files; retain the source run. This also
retains its reference and task metadata. Start a new 00 task for a new reference.
The final command executes 05, 06, 10 and 11, skipping optional review stages 07–09.

Equivalent individual entries are `zero_shot/run.sh`, `yingmusic_svc/run.sh`,
`soulx_singer_svc/run.sh` and `vevo2/run.sh` under `scripts/05_voice_conversion/`.
Each stage-05 result is dry `converted.wav` plus an audit `conversion.json`.
Stage 06 writes 48 kHz stereo PCM-24 WAV and MP3 (192 kbps default; configurable
through `modules.06_mix.mp3_bitrate_kbps`). Use `stage_state.json` to locate the
active successful attempt; top-level `deliverables/` is created by 11.

## Validation and comparison scope

The current tree passed 335 CPU tests and real full-song Vevo2 inference plus
05→06→10→11 acceptance on 2026-11-30. This verifies the deployed stack, not every
GPU, song or clean-machine installation. See [validation history](../VALIDATION.md).

For model comparison, fix the source lead, target reference, pitch policy and
seed, while using each backend's documented steps. Measure ECAPA on identical
source-selected windows of dry vocals. Compute F0 error on a common voiced-frame
intersection and report voiced coverage. Adding a backend changes that
intersection, so recompute the older models' pitch statistics too.

Default stage 06 matches vocal gain per output. A comparison that requires
identical numerical gains must render a separate controlled mix with common
lead/backing/instrumental gains and one shared master scalar. Do not describe
ordinary stage-06 mixes as having fixed gains. Record whether each model was
rerun or an unchanged previous dry output was reused. ECAPA/F0 are diagnostics,
not identity accuracy or subjective quality scores.
