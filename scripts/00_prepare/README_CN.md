# 00 · 准备输入

[English](README.md) · **简体中文** · [运行指南](../../docs/operations_CN.md) · [纯翻唱](../../docs/30_pure_cover_CN.md) · [主翻唱](../../docs/31_style_cover_CN.md)

从仓库根目录执行。先在[任务文件](../../USAGE_CN.md)中填写歌曲和干净的目标人声。纯翻唱（`original`）可省略 `lyrics`，主翻唱（`generated`）必须填写 `lyrics` 和 `style`。

```bash
bash scripts/00_prepare/run.sh --run runs/my_cover --config configs/local/my_cover.yaml
```

产物包括 `source.wav`（48 kHz 立体声）、`reference.wav`（44.1 kHz 单声道）和 `metadata.json`。仅在提供 UTF-8 歌词文件时，00 才会清理歌词并写入 `lyrics.txt`。

`--reference-start` 与 `--reference-duration` 的单位为秒。选择 1–25 秒内能听清人声的片段。此阶段只裁剪参考，不做人声分离。

更换主参考时请新建运行目录。Apple Silicon 在这里添加 `--device mps` 并省略 `--gpu`。后续阶段读取已保存的任务。
