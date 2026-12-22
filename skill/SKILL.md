---
name: music-cover-deploy
description: Set up LightMusic, choose a singing voice, run or resume a cover, inspect deliverables and follow the separate voice training workflow.
---

# LightMusic

**English** · [简体中文](SKILL_CN.md) · [Guides](../docs/README.md)

Start in the checkout containing `scripts/run_baseline.sh`, `src/music_cover` and `configs/pipeline.yaml`. Check the revision, local edits and submodules before changing a deployment. Keep trained voices, media, runs and environment snapshots separate from source changes.

1. Check [setup](../docs/setup.md) and select the [backend](../docs/backends.md) that matches the supplied reference or voice profile. Explicitly select MPS on Apple Silicon. Keep model-specific dependencies in their own runtime.
2. Follow the [single-song commands](../USAGE.md) for a [voice-only](../docs/30_pure_cover.md) or [restyled](../docs/31_style_cover.md) cover. For a folder of songs use [batch conversion](../README_batch.md). Confirm which roles change and whether two voices need separate profiles. Choose a fresh run for independent comparisons.
3. Use `--plan` and `--preflight` for the selected stages. Inspect `applied_semitones` in 02. Stop at 06 for a listening mix. Continue through 11 for a verified package. Preserve source runs used by forks.
4. Use the [training guide](../docs/training.md) only for explicit training, validation or export work. Check dataset identity and checkpoint hashes. For [YingMusic LoRA](../docs/yingmusic_lora.md), pass the task reference and an exported `adapter.pt` or `model.pt`. Keep Seed-VC LoRA validation selection separate from the final test. Use `--voice-reference-policy profile` only when deliberately adopting an exported Seed-VC LoRA reference.
5. Follow [verification and recovery](../docs/operations.md). Report the actual route, model versions, effective shift, output location and checks performed. Distinguish technical success from listening feedback. Check transferred files against their source digests.
