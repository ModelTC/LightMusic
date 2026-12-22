# Choose a voice backend

**English** · [简体中文](backends_CN.md) · [Guides](README.md) · [Train a voice](training.md)

Stage 05 converts the vocals selected in stage 04. Use a **zero-shot** backend to match a short reference, or a **trained** backend to load an exported voice. Both [pure cover](30_pure_cover.md) and [style cover](31_style_cover.md) support the same selection. Set the key in `request.transpose`. Stage 05 adds zero semitones.

## Use a reference clip

Choose a clear solo performance. Stage 00 reads `reference_start` and `reference_duration` in seconds. Use a 1–25 second window. Each zero-shot conversion uses one candidate. The table lists native mono output rates. Only Seed-VC reads the generic `--steps` option.

| `--voice-backend` | Device | Steps / CFG | Output | Required assets |
|---|---|---|---|---|
| `seed_vc` | CUDA, MPS | 30 default / 0.7 | 44.1 kHz | [Seed-VC V1 F0, Whisper-small, BigVGAN, RMVPE and CAMPPlus](../configs/voice_models.lock.json) |
| `yingmusic_svc` | CUDA, MPS | 100 / 0.7 | 44.1 kHz | [YingMusic-SVC, Whisper-small, BigVGAN, RMVPE, CAMPPlus](../configs/yingmusic_svc_assets.lock.json) |
| `soulx_singer_svc` | CUDA | 32 / 3 | 24 kHz | [SoulX-Singer SVC, Whisper-base, RMVPE](../configs/soulx_singer_svc_assets.lock.json) |
| `vevo2` | CUDA | 32 / 1, rescale 0.75 | 24 kHz | [Amphion Vevo2 FM, Vocos, OpenAI Whisper medium](../configs/vevo2_assets.lock.json) |

Follow [setup](setup.md) first. For Apple Silicon use the macOS setup there and pass `--device mps` without `--gpu`. For CUDA, run the common environment line and **only the pair of commands for the selected model** from the project root. Use the locked submodule revisions and the project's shared libraries.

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

The Seed-VC downloader writes `configs/seed_svc.local.yml` and `configs/voice_models.lock.json`. YingMusic reuses shared model assets. SoulX uses the SVC checkpoint with a process-local attention adapter, a full-song F0 grid and at most 30 seconds of Whisper context. Check its omitted voiced frames in `conversion.json` for sparse vocals. Vevo2 runs FM-only conversion in overlapping 24-second windows and loads optional packages from `third_party/vevo2_runtime` only in its worker. Each backend needs its own Whisper variant.

Copy [the original-arrangement example](../configs/examples/cover_original.yaml) to `configs/local/song.yaml` and fill in your song and reference. Lyrics are optional. For a new arrangement, use [the style example](../configs/examples/cover.yaml) and supply lyrics and a style prompt. Run these commands in order. The first checks dependencies. The second produces `runs/song_ying/deliverables/final.mp3`. `--no-review` skips 07–09 and keeps evaluation and delivery.

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review --preflight
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song_ying \
  --voice-backend yingmusic_svc --voice-mode zero_shot --no-review
```

## Use a trained voice

Use CUDA and the complete [exported bundle](training.md) with its matching assets. Point `--voice-profile` to the YingMusic LoRA export or, for other backends, to `voice.json`. A task reference is still required. For RVC, so-vits-svc and Fish, the profile supplies the singing voice. The task reference supports pitch analysis and candidate evaluation.

| Backend | `--voice-mode` | What to set |
|---|---|---|
| `yingmusic_svc` | `lora` | Load [`adapter.pt` or merged `model.pt`](yingmusic_lora.md) with the pinned base. The task reference conditions a single 100-step conversion. |
| `rvc` | `finetuned` | [RVC v2](../configs/rvc_assets.lock.json) uses 48 kHz synthesis and RMVPE. Keep the matching index and manifest. `rvc.index_rate` defaults to 0.5, `rvc.protect` to 0.33. |
| `so_vits_svc` | `finetuned` | [so-vits-svc 4.1](../configs/so_vits_svc_assets.lock.json) uses ContentVec and RMVPE. Use one candidate. `svc.noise_scale` defaults to 0.4. |
| `fish_diffusion` | `finetuned` | [Fish Diffusion](../configs/fish_diffusion_assets.lock.json) uses ContentVec, Parselmouth and NSF-HiFiGAN. Its preset uses `fish.noise_predictor: plms` and `fish.sampler_interval: 10`. |
| `seed_vc` | `finetuned` | Use a full V1 fine-tune and the matching target reference. |
| `seed_vc` | `lora` | Use the pinned V1 base and adapter. The task reference must match the exported reference PCM. To reuse an arrangement with the profile's reference, explicitly pass `--voice-reference-policy profile`. |

**Two singers.** Both profiles must use the same backend and mode. Start with a separate lead/backing pass, then compare against a single voice. For zero-shot use the task reference plus `--backing-reference` and omit both profiles. The backing reference starts at zero and uses the task's reference duration. LoRA with an explicit backing reference requires the `task` policy.

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song_duet \
  --vocal-mode both --both-strategy separate --voice-backend rvc --voice-mode finetuned \
  --voice-profile models/voices/my_voice/rvc/v001/voice.json \
  --backing-voice-profile models/voices/harmony/rvc/v001/voice.json \
  --backing-reference data/raw/references/harmony/reference.wav \
  --voice-candidates 1 --voice-candidate-seeds 42 --no-review
```

## Compare models without regenerating the song

Fork a run with successful upstream stages through 04. The fork checks and references those files, so keep its parent. It carries over the task reference and the vocal routing. For a different primary reference or separation strategy, start a new task.

RVC, so-vits-svc and Fish each provide `create_inference_config/run.sh`. This builds YAML in the order **backend defaults → profile recommendations → explicit options**. A profile path alone does not apply those recommendations. Change `rvc` to `so_vits_svc` or `fish_diffusion` in both the script and profile paths to use those backends.

```bash
vc=scripts/05_voice_conversion
bash "$vc/fork_run.sh" --source-run runs/song_ying --run runs/song_compare
bash "$vc/rvc/create_inference_config/run.sh" \
  --voice-profile models/voices/my_voice/rvc/v001/voice.json \
  --output configs/local/compare.yaml --seed 42
bash scripts/run_baseline.sh --run runs/song_compare --from 05 \
  --config configs/local/compare.yaml --no-review
```

To compare another zero-shot backend, create a fresh fork and replace `--config configs/local/compare.yaml` with e.g. `--voice-backend vevo2 --voice-mode zero_shot`. Fish also offers [a comparison command](../scripts/05_voice_conversion/fish_diffusion/validate/run.sh) with `--run`, `--config` and repeated `--compare-run` arguments. It can execute 05/06 and requires identical source stems.

## Read the results

- Find the successful attempt in `stage_state.json`. Stage 05 writes `converted.wav` and `conversion.json`. For separate voices check `secondary/` as well. A silent backing track is recorded as `silent_backing` in a dual pass. A backing-only run needs audible backing.
- For YingMusic LoRA, check the step and weight hashes in `conversion.json`. For other trained voices, inspect `candidates.json`. When comparing seeds, set matching counts and distinct seeds, e.g. `--voice-candidates 3 --voice-candidate-seeds 42 43 44` for RVC. The top eligible ECAPA score determines `recommended_id`. If no candidate qualifies, `selected_id` may still point to audio for listening, marked `review_required`.
- Compare dry vocals on identical windows, with the same pitch policy and seed. Report voiced-frame coverage alongside F0 errors. ECAPA similarity cannot establish identity or naturalness. Listen for consonants, sustained notes and backing leakage. Stage 06 adjusts gain per output, so use equal stem gains and a shared master gain for a level-controlled comparison.
