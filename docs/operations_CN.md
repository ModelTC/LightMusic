# 运行、检查与恢复翻唱任务

[English](operations.md) · **简体中文** · [文档索引](README_CN.md) · [纯翻唱](30_pure_cover_CN.md) · [主翻唱](31_style_cover_CN.md)

## 选择阶段

从仓库根目录执行，将 `configs/local/song.yaml` 替换成[自己的任务文件](../USAGE_CN.md)。每次独立对比使用新目录。下列前两条命令仅预览和预检。

```bash
bash scripts/run_baseline.sh --config configs/local/song.yaml --plan
bash scripts/run_baseline.sh --config configs/local/song.yaml --preflight
bash scripts/run_baseline.sh --config configs/local/song.yaml --run runs/song --until 06
bash scripts/run_baseline.sh --run runs/song --status
```

| 目标 | 追加到 `bash scripts/run_baseline.sh --run runs/song` 的参数 |
|---|---|
| 复用已有节点并生成评审包 | `--review --from 07` |
| 评估并交付，跳过评审分轨和 MIDI | `--no-review --from 10` |
| 新建一次混音尝试 | `--stage 06 --force` |
| 修好输入后从换声节点重试 | `--from 05` |

`--stage` 运行单个节点。`--from` 和 `--until` 限定有效节点范围。更换参考截取、编曲或调性可能让前序节点失效。可从最早失效处重跑，或由入口检查全流程依赖。强制重混后继续执行到 11，才能从 `deliverables/` 取得新版。

## 实际用了哪个调

查看 `stages/` 下的 `02_pitch_adaptation/attempt_…/artifacts/transposition.json`。实际采用值是 `applied_semitones`。如果与建议不同，核对 `recommended_semitones`、`status` 和 `reasons`。

- `0` 跳过音区分析。−12 到 +12 的整数指定固定移调。纯翻唱的各分轨同步变调，主翻唱由 YuE2 使用移调后的谱面生成。05 不再额外移调。
- `auto` 比较原唱和参考录音的有声基频分布。[02 默认配置](../configs/modules/02_pitch_adaptation.yaml)在 −6 到 +6 半音间搜索，并惩罚过大的移调。`range_references` 使用干净的独唱，确认是歌声才设置 `reference_kind: singing`。否则单曲流程保留原调。有效歌声过短、方向不稳定或改善太小也会保留原调。[批量入口](../README_batch_CN.md)有独立的移调策略。
- 自动模式下查看 `pitch_candidates.csv` 中的候选结果，并用 `score_audio_consistency.json` 检查谱面与音频的一致性。`target_low_midi` 与 `target_high_midi` 配对使用，作为音域软约束。预测只反映给定录音的音区。

## 找到有效产物

以 `stage_state.json` 中记录的尝试为准，编号最大的目录可能对应失败任务。在 `stages/<stage>/attempt_<number>/` 中查看 `inputs.json`、`command.json`、`process.log` 和 `outputs.json` 或 `failure.json`。[调度器](../src/music_cover/engine.py)在复用前检查代码、配置、运行环境和输入的指纹。请保留原始输入及所引用的运行目录。

比较音色时，可把已验证的 00–04 节点复用到新目录。新任务仍引用原任务，依赖它的运行完成并归档前请保留源目录。

```bash
bash scripts/05_voice_conversion/fork_run.sh --source-run runs/song --run runs/take2
bash scripts/run_baseline.sh --run runs/take2 --from 05 --config configs/local/voice-only.yaml
```

覆盖文件只写音色变化。更换分轨策略需要重跑 04。双音色请分别检查主目录与 `secondary/` 的换声报告，核对 `voice_id`、`version` 和权重摘要。分轨分别换声时，空伴唱保持静音。

## 验收完整运行

```bash
PYTHONPATH=src envs/separator/bin/python scripts/verify_review.py runs/song
```

Mac 使用 `envs/review/bin/python`。检查 `deliverables/` 内的 `listen.html`、`final.mp3`、`final.wav` 和 `evaluation.json`。开启评审后可在 `review/index.html` 查看分轨和 MIDI。对照 04、换声后干声与成曲，重点辨别节奏、咬字、跳音、主唱串音和尾音截断。技术检查覆盖文件完整性、时间线和分轨重建。ECAPA 和音高估计不能证明身份或歌词准确性。候选报告中，即使没有合格的 `recommended_id`，`selected_id` 也可能指向供试听的回退结果。
