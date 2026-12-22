# 纯翻唱 · 保留原编曲

[English](30_pure_cover.md) · **简体中文** · [首页](../README_CN.md) · [改用主翻唱](31_style_cover_CN.md)

保留原曲的伴奏和人声时序。单曲使用下方模块化流程，整个文件夹使用[批量换声](../README_batch_CN.md)。两种入口均可直接处理没有歌词文件的歌曲。

## 跑一首歌

复制 [cover_original.yaml](../configs/examples/cover_original.yaml) 至 `configs/local/my_cover.yaml`，按[使用说明](../USAGE_CN.md)填写原曲和目标音色参考音频的路径。以下示例只换主唱，保留原调和原伴唱。

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/lead_only --arrangement original --transpose 0 \
  --vocal-mode lead --until 06_mix
```

试听 `runs/lead_only/stages/06_mix/attempt_001/artifacts/final.mp3`。如需自动选调并使用两份独立训练的音色，可套用 [RVC 示例](31_style_cover_CN.md)，把编曲选项换成 `--arrangement original`，省略 `--style`。

## 流程图

```mermaid
flowchart TD
  Song["歌曲"] --> Entry{"选择入口"}
  Entry -->|单曲| Prep["00 准备原曲和目标音色参考"]
  Lyrics["可选歌词，供评审使用"] -.-> Prep
  Prep --> Score["01 SheetSage2 原曲转谱"]
  Score --> Plan["02 为整首歌选调"]
  Plan --> Sep["04 取原曲人声与伴奏"]
  Entry -->|文件夹| Batch["批量解码、分离和选调"]
  Sep --> Route{"选择要转换的声部"}
  Batch --> Route
  Route -->|both + joint| Total["使用总人声"]
  Route -->|其他模式| Split["用 LeadDuo 拆分主唱和伴唱"]
  Total --> Key["如需移调，同步调整所有轨道"]
  Split --> Key
  LoRA["YingMusic LoRA 权重与参考音频"] -.-> VC
  Key --> VC["05 转换选定声部的音色"]
  VC --> Mix["06 对齐并混入原伴奏与保留声部"]
  Mix -->|批量| Files["MP3 和 TSV 报告"]
  Mix -->|单曲| Out["WAV、MP3 和混音记录"]
  Out -->|继续| Review["可选 07–09 评审"]
  Review --> Check["10 评估与 11 本地交付"]
  Out -->|跳过评审| Check
```

## 节点与产物

编号对应模块化入口。批量脚本复用相同的声部选择与混音逻辑，独立执行分离和音高分析。

| 节点 | 处理与输出 |
|---|---|
| [00](../scripts/00_prepare/README_CN.md) | 解码 `source.wav`、裁剪 `reference.wav`。仅在提供歌词时清理并写入 `lyrics.txt`。 |
| [01](../scripts/01_source_score/README_CN.md) | SheetSage2 在原曲时间轴生成 `score.abc` 和旋律事件。 |
| [02](../scripts/02_pitch_adaptation/README_CN.md) | 保留原调、自动选调或手动指定半音。自动或非零手动移调会分析原曲人声与参考。查看 `transposition.json` 的 `applied_semitones`。 |
| [04](../scripts/04_vocal_separation/README_CN.md) | 复用 02 的分轨，或用 BS-RoFormer 分离。需要单独处理声部时用 LeadDuo 拆分主伴唱。所有轨道同时移调，包括保留音色的声部。核对 `stem_plan.json`。 |
| [05](../scripts/05_voice_conversion/README_CN.md) | 可选 [YingMusic LoRA](yingmusic_lora_CN.md)，使用任务参考和导出的权重。只转换下表指定的声部，不重复移调。查看 `converted.wav`。两轨分别换声时还有 `secondary/converted.wav`。 |
| [06](../scripts/06_mix/README_CN.md) | 对齐换声轨、匹配电平、混入保留声部并控制峰值。查看 `final.wav`、`final.mp3` 和 `mix.json`。 |
| [07](../scripts/07_stem_separation/README_CN.md)–[09](../scripts/09_stem_midi/README_CN.md) | 可选评审生成对齐分轨（07）、成品乐谱（[08](../scripts/08_final_score/README_CN.md)）和分轨 MIDI（09）。 |
| [10](../scripts/10_evaluation/README_CN.md)–[11](../scripts/11_delivery/README_CN.md) | 10 评估混音并写入 `evaluation.json`，11 核验并输出本地 `deliverables/`。[从 06 继续执行](../USAGE_CN.md)时可选择是否评审。 |

## 选择要转换的声部

| 参数 | 混音结果 |
|---|---|
| `--vocal-mode both --both-strategy joint` | 总人声只换一次，不额外叠加原伴唱。 |
| `--vocal-mode both --both-strategy separate` | 主伴唱分别换声。用 `--backing-reference` 或 `--backing-voice-profile` 指定第二个音色。 |
| `--vocal-mode lead` | 新主唱和原伴唱。 |
| `--vocal-mode backing` | 原主唱和新伴唱。需要分离出可听见的伴唱。 |

用 `--transpose -3` 固定降 3 个半音。使用 `--transpose auto` 时请提供歌唱参考，并查看 02 的结果。非零音频移调需要 Rubber Band R3 命令行程序及 FFmpeg 的 `rubberband` 滤镜。批量脚本会在自动选调前检查两项工具。建议抽听声部密集的副歌，确认伴唱里是否有主唱残留。
