# 00 · Prepare the inputs

**English** · [简体中文](README_CN.md) · [Operations](../../docs/operations.md) · [Voice only](../../docs/30_pure_cover.md) · [Restyle](../../docs/31_style_cover.md)

From the project root, start with a [task file](../../USAGE.md) that specifies the song, UTF-8 lyrics and a clean target vocal. A generated arrangement also needs `style`. The original arrangement still needs lyrics.

```bash
bash scripts/00_prepare/run.sh --run runs/my_cover --config configs/local/my_cover.yaml
```

Stage 00 writes `source.wav` (48 kHz stereo), `reference.wav` (44.1 kHz mono), `lyrics.txt` and `metadata.json`. Set `--reference-start` and `--reference-duration` in seconds. Choose a 1–25 second excerpt with audible vocals. This stage crops the reference without separating it.

Start a fresh run for a different main reference. On Apple Silicon add `--device mps` here and omit `--gpu`. Later stages read the saved request.
