# Release highlights

**English** · [简体中文](CHANGELOG_CN.md) · [Validation](VALIDATION.md)

## Unreleased

- [YingMusic-SVC LoRA](docs/yingmusic_lora.md) adds feature extraction, resumable CUDA training and single-song or batch inference with either export format.
- Both [voice-only](docs/30_pure_cover.md) and [restyled](docs/31_style_cover.md) covers support optional transposition, lead-only or backing-only conversion, combined vocals and separate voices. The [batch tool](README_batch.md) accepts folders of songs.
- Apple Silicon adds a native MPS runtime for Seed-VC V1 and YingMusic-SVC zero-shot inference. CUDA also supports SoulX-Singer-SVC and Vevo2 FM-only.
- RVC and so-vits-svc share environment checks. Batch pitch extraction passes its device explicitly. Documentation is paired in English and Chinese.

## Earlier releases

| Version | Main additions |
|---|---|
| 2.0 | Seed-VC V1 LoRA training, audited imports, checkpoint selection and export |
| 1.2 | Fish Diffusion training and inference |
| 1.1 | Portable voice configuration and reproducible training steps |
| 1.0 | RVC and so-vits-svc alongside Seed-VC |
| 0.3 | Voice fine-tuning and candidate comparison |
| 0.1–0.2 | MP3, review stems, MIDI and deployment instructions |

Use Git history for the full experiment logs and older command examples. The [current guides](docs/README.md) describe this checkout.
