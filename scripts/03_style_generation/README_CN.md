# 03 · 生成新编曲

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

`--arrangement generated` 时，YuE2 根据 00 的歌词、02 的 `score_transposed.abc` 和曲风提示生成新编曲。`original` 模式直接跳至 [04](../04_vocal_separation/README_CN.md)。

```bash
bash scripts/03_style_generation/run.sh --run runs/my_cover --style "Upbeat R&B, Rhodes piano, layered vocal harmonies" --seed 42
```

试听 `generated/audio.flac`，确认段落完整、有需要的伴唱。后续按该文件的时序处理，05 再换成目标音色。`--memory-budget-gib` 可覆盖生成预算。CUDA 默认 64 GiB，MPS 默认 16 GiB。
