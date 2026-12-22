# 05 · Convert the selected voices

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

Convert the parts selected at 04 using the reference from 00 or [exported profiles](../../docs/training.md). Use the same vocal routing as 04. This step runs inference and adds no transposition.

```bash
bash scripts/05_voice_conversion/run.sh --run runs/my_cover --voice-backend seed_vc --voice-mode zero_shot
```

See [backend options](../../docs/backends.md). With `both` and `separate`, add `--backing-reference` for a second zero-shot voice or `--backing-voice-profile` for a trained one. Both voices share the backend and mode.

For [YingMusic LoRA](../../docs/yingmusic_lora.md), keep the task reference and pass `--voice-backend yingmusic_svc --voice-mode lora --voice-profile runs/yingmusic/lora/exports/step_002000/adapter.pt`.

Check `converted.wav` and `conversion.json`. For two separate parts, the second result is under `secondary/`. Silent backing is marked `silent_backing` in this case. Backing-only conversion requires audible backing.
