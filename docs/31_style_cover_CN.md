# 主翻唱 · 音乐换风格与换声

[English](31_style_cover.md) · **简体中文** · [首页](../README_CN.md) · [保留原编曲](30_pure_cover_CN.md)

YuE2 根据乐谱、歌词与曲风重新演绎歌曲。换声模型处理的是**新编曲中的人声**。若保留主唱或伴唱，保留的是 03 生成的声部。新编曲的时长、咬字节奏可能与输入不同。

## 首版试听 · 一个音色

将 [cover.yaml](../configs/examples/cover.yaml) 复制到 `configs/local/my_cover.yaml`，按[使用说明](../USAGE_CN.md)填写歌曲、歌词、目标音色与参考窗口。此命令保留原调，用 Seed-VC V1 统一转换总人声。

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/style_first --arrangement generated --transpose 0 \
  --style "Upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies" \
  --vocal-mode both --both-strategy joint --until 06_mix
```

试听 `runs/style_first/stages/06_mix/attempt_001/artifacts/final.mp3`。如需第二个**零样本音色**，换用新运行目录，将 `joint` 改为 `separate` 并添加 `--backing-reference data/raw/references/backing/reference.wav`。此时主伴唱使用不同的参考。拆分声部需要部署 LeadDuo。

## 完整流程 · CUDA 上使用两个训练音色

为 [RVC](backends_CN.md) 准备两份导出的 `voice.json` 档案。任务里保留干净的主唱参考。如果用说话录音，将 `modules.02_pitch_adaptation.reference_kind` 设为 `speech`。使用歌唱参考通常更利于估计音域。

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/style_duet --arrangement generated --transpose auto \
  --style "Upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies" \
  --vocal-mode both --both-strategy separate \
  --voice-backend rvc --voice-mode finetuned --voice-candidates 1 \
  --voice-profile models/voices/lead/voice.json \
  --backing-voice-profile models/voices/backing/voice.json \
  --review
```

`--review` 会开启模板默认关闭的 07–09。试听 `runs/style_duet/deliverables/final.mp3`。若主伴唱分开处理但**共用音色**，省略 `--backing-voice-profile`。若只换一轨，选择 `--vocal-mode lead` 或 `--vocal-mode backing`，只保留要用的 `--voice-profile`，省略 `--both-strategy`。

## 流程图

```mermaid
flowchart TD
  Prep["00 原曲、歌词和参考"] --> Score["01 SheetSage2 原曲转谱"]
  Score --> Key{"02 如何选调？"}
  Key -->|0| Pass["保留原谱"]
  Key -->|auto| Range["匹配音域，检查可信度"]
  Key -->|指定半音| Shift["按实际采用值移调乐谱"]
  Range --> Shift
  Pass --> Gen["03 YuE2 根据乐谱、曲风和歌词生成新编曲"]
  Shift --> Gen
  Gen --> Sep["04 分离新编曲中的人声和乐器"]
  Sep --> Route{"选择要转换的声部"}
  Route -->|both + joint| Joint["05 统一转换总人声"]
  Route -->|其他模式| Duo["04 用 LeadDuo 拆分主伴唱"]
  Duo -->|lead 或 backing| Single["05 只换一轨，保留另一轨"]
  Duo -->|both + separate| Dual["05 主伴唱分别换声"]
  LoRA["YingMusic LoRA 权重与参考音频"] -.-> Joint
  LoRA -.-> Single
  LoRA -.-> Dual
  Joint --> Mix["06 对齐并混入新伴奏"]
  Single --> Mix
  Dual --> Mix
  Mix -->|评审| Stems["07 评审分轨"]
  Mix -->|评审| Final["08 成品转谱"]
  Stems --> Midi["09 分轨 MIDI"]
  Final --> Midi
  Midi --> Eval["10 技术评估"]
  Mix -->|跳过评审| Eval
  Eval --> Package["11 核验与本地交付"]
```

## 节点与产物

| 节点 | 处理与核对点 |
|---|---|
| [00](../scripts/00_prepare/README_CN.md) | 解码 `source.wav`、清理 `lyrics.txt`、裁剪 `reference.wav`。 |
| [01](../scripts/01_source_score/README_CN.md) | 提取原曲旋律和时序。查看 `score.abc` 与 `events.json`。 |
| [02](../scripts/02_pitch_adaptation/README_CN.md) | 按选定调性生成 `score_transposed.abc`。检查 `transposition.json`。使用 `auto` 时，若歌唱音域依据不足，即使推荐值非零，实际值 `applied_semitones` 也可能为 0。 |
| [03](../scripts/03_style_generation/README_CN.md) | YuE2 生成 `generated/audio.flac`。在这里确认歌词、段落和伴唱。若缺少伴唱，试着修改曲风提示或随机种子。 |
| [04](../scripts/04_vocal_separation/README_CN.md) | 用 BS-RoFormer 提取新伴奏和总人声。需独立处理声部时再用 LeadDuo 拆分。新编曲已包含目标调性。 |
| [05](../scripts/05_voice_conversion/README_CN.md) | 可选 [YingMusic LoRA](yingmusic_lora_CN.md)，使用任务参考和导出的权重。转换选中声部，不再次移调。分别换声时对比 `converted.wav` 和 `secondary/converted.wav`，核对两份 `conversion.json`。 |
| [06](../scripts/06_mix/README_CN.md) | 对齐时间、匹配增益、混音并控制峰值。检查 `final.wav`、`final.mp3` 和 `mix.json`。只需试听可用 `--until 06_mix`。 |
| [07](../scripts/07_stem_separation/README_CN.md) | 整理对齐的评审分轨和 `stems.json`。统一换声没有独立的伴唱演唱轨。 |
| [08](../scripts/08_final_score/README_CN.md) | 将最终混音转写为成品乐谱和 `chords.mid`。 |
| [09](../scripts/09_stem_midi/README_CN.md) | 根据分轨和和弦导出各轨 MIDI 和 `midi.json`。 |
| [10](../scripts/10_evaluation/README_CN.md) | 用 `evaluation.json` 检查混音与已启用的指标。试听咬字与声部串音。 |
| [11](../scripts/11_delivery/README_CN.md) | 核验并将本地交付文件汇总至 `deliverables/`。`--no-review` 跳过 07–09，保留 10 和 11。 |
