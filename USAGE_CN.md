# 单曲使用说明

[English](USAGE.md) · **简体中文** · [首页](README_CN.md) · [批量换声](README_batch_CN.md)

## 1. 准备任务

[部署](docs/setup_CN.md)完成后，从仓库根目录操作。以下模板**二选一**。

| 模板 | 结果 | 流程图 |
|---|---|---|
| [cover_original.yaml](configs/examples/cover_original.yaml) | 保留原伴奏与时序，初始设置为原调 | [纯翻唱](docs/30_pure_cover_CN.md) |
| [cover.yaml](configs/examples/cover.yaml) | 用 YuE2 重新编曲，初始设置为自动选调 | [主翻唱](docs/31_style_cover_CN.md) |

```bash
mkdir -p configs/local
cp -n configs/examples/cover_original.yaml configs/local/my_cover.yaml
```

编辑 `configs/local/my_cover.yaml`。任务中的相对路径从仓库根目录解析，启动脚本自动加载项目环境。

- 两种工作流都要填写 `request.song` 和 `request.reference`，使用训练式音色档案时也一样。
- 目标人声要干净。`reference_start` 和 `reference_duration` 按秒填写，请在录音内选择 1–25 秒的窗口。00 只裁剪参考，不为它分离人声。
- **纯翻唱**（`original`）可省略 `request.lyrics` 或命令行参数 `--lyrics`，无需占位文件。若希望在评审包中查看歌词，可提供歌词文件。复用已有任务时，在 `request` 下设置 `lyrics: null` 或传入 `--lyrics ""` 可清除旧路径，请从 00 开始运行。
- **主翻唱**（`generated`）必须填写 `request.lyrics` 和 `request.style`。曲风提示可描述律动、乐器和伴唱，例如 `upbeat R&B, syncopated bass, Rhodes piano, layered chorus harmonies`。
- 提供歌词时请使用 UTF-8 编码，推荐用 `[Verse]` 和 `[Chorus]` 标明段落。使用带时间戳的 LRC 时，00 只保留带时间戳的歌词行。
- 如需将 MP3 从默认的 192 kbps 提高到 320 kbps，设置 `modules.06_mix.mp3_bitrate_kbps` 为 `320`。

## 2. 预检和执行

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --plan
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --preflight
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml --until 06_mix --run runs/my_cover
```

`--plan` 展示阶段和依赖，`--preflight` 检查所选资源。输入解码和缓存核验会在执行时进行。三条命令使用相同的设备与模型参数。

| 设备 | 参数 |
|---|---|
| Linux / CUDA | 默认使用 0 号卡。可用 `--gpu 1` 选择其他 GPU。 |
| Apple Silicon / MPS | 追加 `--device mps`，省略 `--gpu`。若在 YAML 里写入 `device: mps`，移除 `gpu` 字段。选择 Seed-VC V1 或 YingMusic-SVC 的 `zero_shot` 模式。 |

生成新编曲时，`--memory-budget-gib` 可覆盖 YuE2 的内存预算。未指定时 CUDA 默认 64 GiB，MPS 默认 16 GiB。预算用于规划推理，实际占用可能超出预算。

## 3. 选择声部和调性

| 换声方式 | 命令行参数 | 混音中的人声 |
|---|---|---|
| 统一换声，新任务默认 | `--vocal-mode both --both-strategy joint` | 换声后的总人声 |
| 分别换声 | `--vocal-mode both --both-strategy separate` | 两条独立换声结果 |
| 只换主唱 | `--vocal-mode lead` | 新主唱和保留的伴唱 |
| 只换伴唱 | `--vocal-mode backing` | 保留的主唱和新伴唱 |

除 `joint` 外都需要 LeadDuo。`separate` 的两轨共用后端、推理模式和调性，默认共用音色。零样本模式用 `--backing-reference` 指定第二个音色，训练式模型用 `--backing-voice-profile`。伴唱参考从第 0 秒开始，沿用任务设置的截取时长。[双音色示例](docs/31_style_cover_CN.md)

`--transpose 0` 保持原调，`--transpose -3` 指定降 3 个半音（支持 −12 到 +12），`--transpose auto` 自动选调。自动选调使用歌唱参考时，将 `modules.02_pitch_adaptation.reference_kind` 设为 `singing`。若有更长的干净歌唱录音，可在同一模块的 `range_references` 中填写路径列表作为音域依据。未提供时 02 使用任务裁剪的参考。

默认搜索范围为 −6 至 +6 半音。参考是说话录音、有效人声太短或多项判断不一致时，系统可能保留原调。请在 `transposition.json` 查看推荐值 `recommended_semitones` 和实际值 `applied_semitones`。[批量入口](README_batch_CN.md)的自动选调策略有所不同。

## 4. 选择换声后端

为 05 选一个 `--voice-backend` 和一个 `--voice-mode`。请先准备对应的[模型文件](docs/backends_CN.md)。

| 后端 | 模式 | 音色来源 |
|---|---|---|
| `seed_vc`（V1） | `zero_shot`、`finetuned`、`lora` | 参考音频，训练式模式另需档案 |
| [`yingmusic_svc`](docs/yingmusic_lora_CN.md) | `zero_shot`、`lora` | 参考音频。CUDA 上的 LoRA 模式另用 `--voice-profile` 指定 `adapter.pt` 或 `model.pt` |
| `soulx_singer_svc`、`vevo2`（FM-only） | `zero_shot` | 参考音频 |
| `rvc`、`so_vits_svc`、`fish_diffusion` | `finetuned` | 导出的歌手音色档案 |

```bash
bash scripts/run_baseline.sh --config configs/local/my_cover.yaml \
  --run runs/my_svc_cover --until 06_mix --voice-backend so_vits_svc \
  --voice-mode finetuned --voice-candidates 1 --voice-profile models/voices/lead/voice.json
```

上面的 CUDA 示例需要与后端匹配的[导出档案](docs/training_CN.md)。so-vits-svc 只允许一个候选。Seed-VC LoRA 默认要求任务参考与档案参考一致，若希望直接使用档案参考，请明确指定 `--voice-reference-policy profile`。`--steps` 适用于 Seed-VC，其他零样本后端使用固定预设。

## 5. 试听、续跑与对比

第一版混音位于 `runs/my_cover/stages/06_mix/attempt_001/artifacts/final.mp3`。在 `mix.json` 查看对齐、声部和待复核标记。重跑后从 `stage_state.json` 定位当前 attempt。若执行失败，查看该次的 `process.log` 和 `failure.json`。

```bash
bash scripts/run_baseline.sh --run runs/my_cover --status
bash scripts/run_baseline.sh --run runs/my_cover --from 07_stem_separation --review
```

第二条命令会补齐分轨、转谱、MIDI、评估与本地交付。若跳过 07–09，改用 `--from 10_evaluation --no-review`。两个任务模板初始都关闭了 07–09。打开 `runs/my_cover/deliverables/listen.html`，或播放运行目录内的 `deliverables/final.mp3`。

- `--stage 05` 只执行单个阶段，要求上游结果有效。`--force` 为选中的阶段创建新 attempt。若改了声部策略或调性，请从统一入口重新执行，省略 `--from`，以便更新受影响的阶段。
- 对比相同编曲、相同参考下的不同模型时，可复用核验过的 00–04 成果。请保留源运行目录。若要更换主参考，请从 00 新建任务。

```bash
bash scripts/05_voice_conversion/fork_run.sh --source-run runs/my_cover --run runs/compare
bash scripts/run_baseline.sh --run runs/compare --from 05 --until 06 \
  --voice-backend yingmusic_svc --voice-mode zero_shot
```
