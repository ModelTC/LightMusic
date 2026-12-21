# 09 · 分轨转写为 MIDI

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

读取 07 的对齐分轨和 08 的 `chords.mid`。Basic Pitch 估计有音高的音符。鼓点候选由不同频带的起音检测得到。

```bash
bash scripts/09_stem_midi/run.sh --run runs/my_cover --review
```

查看 `midi.json`、`notes/`、`midi/` 下各轨文件和 `midi/arrangement_estimate.mid`。120 BPM 是用于保留绝对时间的时间基准，不能据此推断原曲速度。编辑前请核对鼓点与重叠音符。

`modules.09_stem_midi` 下 `onset_threshold` 和 `frame_threshold` 分别默认 0.5 和 0.3，`minimum_note_ms` 默认 90。
