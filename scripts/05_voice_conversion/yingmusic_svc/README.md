# YingMusic 歌曲换声

`run.sh` 调用 [cover.py](cover.py) 中的 `convert_song()`，将参考人声和原曲合成为 48 kHz、双声道、192 kb/s 的 MP3。激活 LightMusic Python 环境后，在仓库根目录运行以下命令。

```bash
bash scripts/05_voice_conversion/yingmusic_svc/run.sh \
  --input_audio reference.wav \
  --input_music song.mp3 \
  --output_audio cover.mp3
```

脚本使用参考音频的前 15 秒。默认 `--keep_original_harmony false` 对整条人声换声，再混回原伴奏。传入 `--keep_original_harmony true` 时，LeadDuo 会先分出主唱与和声，最终混合新主唱、原和声和原伴奏。`--seed` 默认为 42。

**运行要求**：Python 3.11、可用的 CUDA GPU、与之匹配的 PyTorch 和 torchaudio、`audio-separator`，以及带 `libmp3lame` 的 FFmpeg 和 ffprobe。模型需要一级人声分离权重和 YingMusic-SVC 权重，开启保留和声时再准备 LeadDuo。[环境依赖](../../../docs/03-environment.md) · [YingMusic 模型](../../../docs/26_yingmusic_svc.md) · [LeadDuo 权重](../../setup/download_lead_duo.py)

已有的阶段任务仍可使用 `run.sh --run <任务目录>`。
