# Verification and compatibility

**English** · [简体中文](VALIDATION_CN.md) · [Checks for contributors](CONTRIBUTING.md) · [Run and recover](docs/operations.md)

## Check a change

Keep the audio, seed, reference crop and checkpoints fixed across comparisons. If you supply lyrics, use the same file. Save each run separately. Compare recordings at similar loudness.

| Test | Evidence to check |
|---|---|
| Lyrics | Run `original` without lyrics through delivery. Stage 00 should omit `lyrics.txt`. With lyrics and review enabled, check `review/lyrics_input.txt`. The `generated` workflow must still require lyrics. |
| Original arrangement, fixed nonzero shift | Stage 03 is absent. The separated tracks share one shift. The mix retains the original duration. |
| Generated arrangement, automatic shift | Inspect the decision in 02 and any truncation in 03. Compare output timing with the generated audio. |
| Two converted voices | Check the two profile hashes, converted tracks and post-gain stems. An active backing part should be audible. |
| [YingMusic LoRA](docs/yingmusic_lora.md) | Resume a short run. Check that the next update advances the step. Compare decoded dry vocals from `adapter.pt` and `model.pt` at that same step, then repeat without weights to check zero-shot. |
| Batch mode | Confirm one output per input and requested backend. Check the TSV and resume behavior after a setting changes. |
| Final delivery | Decode WAV and MP3. Verify the bundle, links and stem reconstruction. Listen for missing phrases and balance. |

```bash
source scripts/environment.sh
envs/separator/bin/python scripts/verify_review.py runs/song
```

For Mac, use `envs/review/bin/python`. A successful technical check confirms the declared artifacts. Only listening can tell whether the performance meets the target. An ECAPA cosine score measures similarity to the chosen recording and varies with register, separation leakage and speech versus singing.

## Integration check on CUDA

The post-merge H100 check used the same 32-second excerpt for both workflows.

| Route | Result |
|---|---|
| Original arrangement, so-vits-svc lead, +1 semitone, review disabled | All 8 enabled stages passed. Output duration was 32.00 s. |
| YuE2 arrangement, two separate RVC profiles, automatic key, full review | All 12 stages passed. The speech reference led to a provisional −2 semitone recommendation and an applied shift of 0. Output duration was 31.92 s. |
| Batch mode, both backends, joint vocals | Both 32 s MP3s passed alignment. Batch automatic pitch applied −2 semitones. Both reports flagged the short source. |

The independent verifier checked gain-adjusted stems on both runs. For the reviewed run it checked 232 payload files and 12 audio stems. Maximum reconstruction error was 1.43 × 10⁻⁷ or less. This check used excerpts and covered CUDA inference. The MPS checks covered command planning only.

## Historical deployment evidence

- Upstream compared `2c532ef` and `ab9454a` on an RTX 5090. Short Seed-VC and YingMusic outputs, separation and the YuE2 sample matched in decoded audio. The score files matched byte for byte. Maximum RMVPE F0 difference was 0.000275 Hz. The original-arrangement run passed with and without review.
- The Apple Silicon integration recorded Seed-VC V1 and YingMusic-SVC zero-shot runs on M5. See [setup](docs/setup.md) for supported routes. Preflight on another machine before running inference.
- Git revision `5dde1e0` retains the upstream validation log. Check `git show 5dde1e0:VALIDATION.md` for the historical model comparisons, exact hardware and limitations.
