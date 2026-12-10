# Validation history

## RTX 5090 regression check for Apple Silicon support (2026-12-10)

Compared upstream `2c532ef` with `ab9454a` on the same RTX 5090, using
isolated checkouts and the same CUDA environments, inputs, weights and seeds.
CUDA was masked to the 5090 by UUID on a host that also has a 4090.

| Real inference | Compared outputs |
| --- | --- |
| Seed-VC V1 (30 steps) and YingMusic-SVC (100 steps) | Each used the same 10-second lead and 10-second reference. Each branch produced 440,832 mono frames at 44.1 kHz per backend. Decoded samples matched exactly between branches. |
| BS-RoFormer and two-model lead separation | Vocals and instrumental matched exactly. With a stereo vocal input, lead and backing also matched exactly. |
| SheetSage2 and RMVPE | The source ABC and MIDI matched byte for byte. Maximum absolute F0 difference was 0.000275 Hz, with identical RMS and hop size. |
| YuE2-3B | The upstream `examples/song.json` and `examples/melody.abc` with a 28 GiB budget produced identical stereo PCM at 48 kHz (1,067,456 frames). Both runs completed without truncation. |

The PR controller also completed the 10-second original-arrangement workflow
with and without review. With review enabled, speaker evaluation succeeded and
delivery validation passed for the 48 kHz stereo mix, 12 audio stems and MIDI
package. Maximum stem reconstruction error was 1.42e-7. This route skips stage
03 by design. YuE2 generation was tested separately above.

The initial YingMusic check failed on both revisions because TorchAudio 2.9.1
lacks `sox_effects`. Both passed using the host's existing PyTorch and
TorchAudio 2.8.0+cu128 environment. A mono lead-separation input was also
rejected by both revisions. The comparison above used the required 44.1 kHz
stereo input. No shared packages or model weights were replaced.

## Vevo2 FM-only — local deployment verified on 2026-11-30

Stage 05 uses the existing base (Torch/Torchaudio 2.8.0+cu128,
Transformers 4.57.3). The before/after base package freeze is byte-identical.
OpenAI Whisper, more-itertools and json5 are pinned in a project-local dependency
directory loaded only by the Vevo2 process. No global Transformers or upstream
Amphion source files were changed.

| Check | Observed result |
|---|---|
| CPU regression | 335 tests passed, including six Vevo2 tests |
| Attention compatibility | FP32 attention exactly matched independent legacy Transformers calculations at toy and actual head sizes; full diffusion forward and noncausal visibility passed |
| Inference weights | Strict state load and tensor equality: FM 362,867,840 parameters, tokenizer inference 38,011,792, Vocos 255,042,434; 120 unused tokenizer training decoder/output keys explicitly audited |
| Smoke test | 12 seconds; 32 steps / 64 decoder forwards; exact native frames |
| Full controlled conversion | Qilixiang, same 16-second Sun Yanzi prompt; 299.200125 seconds / 7,180,803 frames at 24 kHz |
| Context and coverage | 13 windows at most 24 seconds, no missing samples; only 1,917 samples of final token-grid padding removed |
| Performance | 36.731 seconds inference, 16.737 seconds model load; 6.007 GiB peak CUDA allocated on H100; excludes asset checks |
| Standard integration | Verified 00–04 fork of the prior Lvzhou/YYX task; actual 05→06→10→11 completed; optional 07–09 disabled |
| Environment compatibility | Existing Seed-VC, YingMusic and SoulX import/asset preflight passed after deployment |
| Controlled MP3s | Four 48 kHz stereo / 320 kbps mixes; 299.200125 seconds each; complete decode, zero full-scale samples |

Only Vevo2 inference is new in the Qilixiang comparison. The unchanged verified
Seed-VC, YingMusic and SoulX dry outputs were reused; all four sets of metrics and
mixes were recomputed. Identical source-selected 18 x 12-second windows were used
for ECAPA, with the same full 16-second inference prompt as the reference. Pitch
uses 17,459 common voiced 10-ms frames across all four outputs, without octave
folding. The shared stem gains are 1 and master scalar is 0.6118951916.

| Backend | ECAPA window mean | ECAPA pooled | Median F0 error (cents) | Mean F0 error (cents) | Within 50 cents |
|---|---:|---:|---:|---:|---:|
| Vevo2 | 0.686785 | 0.786542 | 22.3547 | 48.6490 | 81.4651% |
| Seed-VC | 0.737205 | 0.831730 | 11.2981 | 19.4383 | 94.1978% |
| YingMusic | 0.736402 | 0.833486 | 12.3629 | 23.1496 | 92.1359% |
| SoulX | 0.641665 | 0.747680 | 6.0541 | 11.6176 | 97.1533% |

On this sample Vevo2 has higher reference similarity than SoulX, lower than
Seed-VC/YingMusic, and greater pitch error than all three. These are descriptive
single-song diagnostics, not general rankings, identity accuracy or listening
scores. The evaluation reference is not held out. Four-way F0 values differ from
previous three-way reports because the common-frame intersection changed.
See the [integration guide](docs/28_vevo2_svc.md). Audio and complete experiment
evidence remain outside Git.

## SoulX-Singer-SVC — local deployment verified on 2026-11-27

The optional 05 backend ran in the existing base environment. Package freeze
before/after was byte-identical: no new environment or package installation.
The same verified 00–04 reference and arrangement were reused for the new run.

| Check | Observed result |
|---|---|
| CPU regression | 329 tests passed, including 13 SoulX tests |
| Attention compatibility | FP32 layer tests exactly matched the independent Transformers 4.41.2 oracle, including actual head size and masks |
| Checkpoint | Strict load; all 541 named parameter tensors exactly matched before FP16 conversion |
| Weighted smoke test | 12 seconds, 25-second reference; one 32-step/64-forward chunk, exact output length |
| Full pipeline | 05→06→10→11 succeeded; 00–04 reused, optional review 07–09 disabled |
| Full conversion | 253.598708 seconds at 24 kHz; 13 chunks, 51.013 seconds inference, RTF 0.2012 |
| Native timing and coverage | Exact 6,086,369 input/output frames; zero omitted voiced F0 frames |
| GPU memory | 2.753 GiB peak CUDA allocated during inference; 2.036 GiB during F0 extraction, H100 |
| Controlled exports | Three newly mixed 48 kHz stereo / 320 kbps MP3s, common stem gains and master scalar |

The initial full-song attempt caught an upstream segmentation defect: merging
short and long intervals produced a 38.4-second input despite the 30-second
Whisper context limit. The adapter now divides only oversized selected intervals
on the F0 grid and bounds their preceding context; selected write coverage is
unchanged. Tests cover this case and a subsequent fresh attempt completed. The
upstream source, attention weights, 32-step CFM algorithm and CFG 3 remain pinned.

The three-way comparison reused the prior verified Seed-VC (30 steps) and
YingMusic (100 steps) dry outputs; it did not rerun those models. All metrics and
listening mixes were recomputed. The same 25-second prompt and fifteen 12-second
source-selected windows were used. Dry ECAPA window means: SoulX 0.626545,
Seed-VC 0.751586, YingMusic 0.736058. On 13,715 common voiced frames, mean absolute
pitch errors were 10.3526, 11.7604 and 12.2010 cents respectively. The new three-way
intersection differs from the older two-way pitch comparison.

This single-song result indicates lower ECAPA reference similarity for SoulX but
lower mean/p90 pitch error; it does not establish general or subjective model
quality. The prompt is also the evaluation reference, not held-out data. Complete
controls, per-window vectors, F0 arrays and MP3 re-extraction results remain in the
local experiment/delivery records. Recordings, model weights and run artifacts
are excluded from Git. See the [integration guide](docs/27_soulx_singer_svc.md).

## YingMusic-SVC — local deployment verified on 2026-11-27

The optional stage-05 backend ran in the existing general base environment
(Python 3.11.13, Torch/TorchAudio 2.8.0+cu128). No new environment or training was
required. The official source and eight inference assets were checksum-verified.

| Check | Observed result |
|---|---|
| CPU regression | 316 tests passed, including six YingMusic contracts |
| Source and staged publication checks | Passed; no new release-check warnings |
| Native checkpoint loading | All 245 trainable parameter tensors exactly matched |
| Multi-chunk smoke test | 12-second source, 25-second prompt, three 100-step chunks |
| Fresh full-song pipeline | 00–06, 10–11 succeeded; 07–09 review stages disabled |
| Full-song conversion | 253.6 seconds, 54 chunks at 100 steps, 122.76 seconds inference |
| Peak CUDA allocated memory | 3.62 GiB on H100; excludes other processes and driver memory |
| Raw vocal F0 diagnostic | Verified; median absolute error 6.25 cents, 90th percentile 21.85 cents |
| Mix and MP3 | No mixing warnings; 48 kHz stereo, 320 kbps, complete MP3 decode |
| Delivery integrity | 117 stage output records checked; download SHA256 matched |
| Resume | Reused successful 00–06 without rerunning models |

The reference window was explicit and no prompt truncation occurred. Stage 05
used seed 42, CFG 0.7, FP16 and zero additional transposition. Raw converted audio
was checked before mixing; its duration differed from the source by less than one
512-sample hop. F0 diagnostics use RMVPE after measured latency correction without
chroma folding. They are model estimates, not listening scores. The generated
song's lyrics, perceived timbre and musical quality still require human listening.
This is local inference evidence, not a universal fresh-machine installation or a
new GitHub release. Recordings, weights and generated audio remain outside Git.

## v2.0 — 2026-11-20

This release packages the verified H100 working tree. The scope below separates CPU checks, existing-artifact compatibility, and real GPU generation.

| Check | Result | Scope |
|---|---|---|
| Full CPU regression | 301 tests passed | Includes native LoRA model/adapter/optimizer wiring without training steps |
| Clean lightweight CI environment | 27 tests passed | 24 LoRA workflow tests plus 3 publication-checker tests; no Torch or model weights required |
| Source/config/document checks | Passed | Python and Shell syntax, configuration parsing, stage entry files, local documentation links |
| Native LoRA patch | Verified | Pinned Seed-VC commit and patch/file hashes |
| Existing LoRA compatibility | Passed | 111 dataset clips, a completed 1,000-step adapter, exported voice profile, and unchanged protected state |
| Real V1 zero-shot generation | Stages 00–06 passed | New arrangement and conversion using a 25-second target reference; final duration 253.5987 seconds |
| Audio integrity | Passed | Full MP3 decode, 69 stage artifact hashes, and matching server/download hashes; no mixing warnings |

The v2.0 packaging step does not retrain a model. Existing LoRA training evidence remains in local runs; user recordings and generated audio are excluded from Git. Human listening and universal fresh-machine installation are not claimed. The GitHub-hosted workflow runs after publication; the pre-publication result above was reproduced in a clean local CI environment.

Raw environment fingerprints may retain historical wheel provenance and are reported separately by the publication checker; they are not portable installation requirements. They remain byte-preserved to avoid invalidating existing run identities.

The sections below preserve earlier release evidence.

本版纳入 Fish Diffusion 独立训练/推理、优化方案及部署文档，保留原有 Seed-VC、SVC、RVC 和 00–11 主流程。发布前对当前源码重新执行以下检查；真实歌曲证据另列在下节。

| 检查 | 本次结果 |
|---|---|
| 自动测试 | 既有 `envs/separator/bin/python` 执行 255 项回归，全部通过；该解释器用于测试，Fish 训练和推理仍是 base |
| 源码与文档 | Python/Shell 语法、配置解析、模块入口、本地文档链接及 Git whitespace 检查通过 |
| 源码锁 | 同步 201 个项目 Python/Shell 文件的 SHA256；发布文件清单扫描媒体、权重和常见凭据格式 |
| 部署 Skill | 格式检查通过；本轮文档复核另有 101 段 Bash 语法、44 条 Fish 命令参数和两个配置 `--plan` 检查 |
| Fish 训练预检 | 既有 base 实际加载公共声学底模和配套组件；193 个非歌手张量全部匹配，新歌手 embedding 初始化，55,061,632 个可训练参数 |
| Fish 推理预检 | `manual_20261105` 人物 profile 的正式 05 入口预检通过 |
| 其他路线预检 | 当前单依纯 SVC、RVC 配置预检通过 |
| 当前服务器限制 | 7830 的 base 仍缺少 `munch`，Seed-VC 预检失败；这是已记录的环境缺项，不能宣称当前机器所有路线均可立即推理 |
| 发布范围 | 4 个原有 gitlink commit 不变；Fish 使用锁定 checkout 和随仓库提供的补丁；模型、音频、数据集、runs、环境和凭据不提交 |

本轮发布复核没有重新训练歌手模型或生成整首歌。Fish 五阶段训练与 05→06 的真实成功证据为下面的手动版本；新机器全量安装、Fish 07–11 和主观听感不属于此次复核。

发布检查保存在服务器 `cache/publish_v1_2_20261105/`，含 tests.log、source_check.json、runtime_checks.json、source_audit.json 与 release_files.json。部署依赖及权重见 [Skill](skill/SKILL.md)，完整手动步骤见 [Fish 实操](docs/24_fish_diffusion_manual.md)。

---

# Fish Diffusion 手动训练与 05→06 验证（2026-11-05，v1.2）

用户从单依纯原始录音重新分离、创建配置、准备数据/特征、训练 5000 步、验证和导出，随后完成《绿洲》的 05 换声与 06 混音。本文是对已完成运行的只读核验，不表示本轮文档更新重新跑了训练。

| 项目 | 运行记录 |
|---|---|
| 数据 | 96 段训练 / 719.273 秒 / 24 录音组；validation/test 各 8 段 / 59.951 秒 / 2 组 |
| 训练 run | `runs/voice_training/shan_yi_chun_fish_manual_20261105`，五阶段均 succeeded |
| 底模加载 | 193 个非歌手张量匹配，初始化 speaker embedding；55,061,632 个声学参数更新 |
| 训练/推理 Python | `/opt/conda/bin/python`，Torch 2.8.0+cu128 |
| 人物档案 | `models/voices/shan_yi_chun/fish_diffusion/manual_20261105/voice.json`，selected_step=5000 |
| 歌曲 run | `runs/lhd_lv_zhou_shan_yi_chun_fish_manual_20261105`，05/06 均 attempt_001 succeeded |
| 05 同参考 ECAPA | 0.7619887590；音高误差 ≤1 半音占比 98.1959% |
| 最终音频 | `stages/06_mix/attempt_001/artifacts/final.wav` / `final.mp3`，257.3986875 秒、48 kHz 双声道 |

训练 checkpoint SHA256：`6a36aa898efa1e03fcc9596596c66372a2d1f7aaff1eddabcb1a3e1826c9e403`；导出 model.ckpt SHA256：`5f5c9f7bc8e12ac74fdb54b7029b01796483eef20150be91c86835bf37d88816`；最终 MP3 SHA256：`5e199ae0943e827dd4df7bac2cafe9db6690f7600ef48c1dc12451332a496699`。检查点含优化器等状态，不能与导出模型混用。

训练证据在训练 run 的 state.json、stages/02_train/attempt_001/artifacts/training.json、03_validate 验证报告及 04_export 记录；整曲指标来自歌曲 05 的 candidates/candidate_001/diagnostics/metrics.json。没有声称已运行可选整曲对比、所有独立 test 片段或 Fish 07–11。技术通过不等于主观听感验收。

手动流程和输入输出见 [实操手册](docs/24_fish_diffusion_manual.md)。之前优化实验使用 95 段数据，计数/指标见 [优化报告](docs/23_fish_diffusion_optimization.md)，与本次从原录音重新生成的数据分开记录。

---

# v1.1 发布前复核（2026-11-04）

本版纳入 v1.0 之后的 base 运行适配、配置生成与路径迁移、统一音色验收、以及 `skill/` 部署指南。模型、素材、训练数据和生成音频不随 Git 发布。

| 检查 | 本次结果 |
|---|---|
| 自动测试 | 使用既有 `envs/separator/bin/python` 执行全套 233 项测试，全部通过；含此前 base 缺少 mido 而未执行的评审模块测试 |
| 源码、配置与文档 | 语法、配置解析、模块入口、本地文档链接、Git whitespace 检查通过；新增 `skill/` 进入源码检查范围 |
| 发布源码锁 | 182 个 Python/Shell 文件的 SHA256 同步并核对 |
| 部署 Skill | 格式检查通过；34 个脚本入口及参数检查通过，四条路线的 00–06 静态配置计划通过 |
| 当前机器预检 | 7830 的 01、02（auto）、03、04、06 及单依纯 SVC/RVC 05 预检通过 |
| 当前机器限制 | 7830 base 的 Seed-VC 预检因缺少 `munch` 失败；未安装或改变环境，不能声称此机当前所有路线可立即运行 |
| 发布范围 | 四个上游子模块 commit 保持不变；排除模型、音频、环境、缓存、runs、data/voice_training 和临时认证文件 |

预检只检查资源和导入，不等于模型已经推理。本次发布没有重新训练或重新生成整首音乐；新机器从零安装、全部路线在该机器的 GPU 推理和人工听感不属于这次发布复核。

本次检查保存在服务器 `cache/publish_v1_1_20261104/`，包括 `tests.log`、`runtime_checks.json`、`source_check.json`、发布文件清单和源码审计记录。模型权重、Python 依赖与部署边界见 [部署 Skill](skill/SKILL.md)；当前完整功能说明见 [USAGE](USAGE.md)。

## 当日已完成的 SVC 真实音频验证

此前验收逻辑修复使用单依纯 4000 步模型与《绿洲》，复用原 00–04，实际完成 05 `attempt_003` 和 06 `attempt_002`。模型与推理参数未改变，原始转换音频解码样本与旧尝试完全相同；修复的是评价与后续输出行为。

- 成品长 257.3986875 秒，48 kHz 双声道，WAV 为 PCM24，同时输出 MP3。
- ECAPA 为 0.6645258665，F0 在 ±1 半音内占比为 99.6183%；这些为自动诊断，不是主观质量或身份百分比。
- 活跃人声包络采用 11 个窗口，排除静音开头/结尾，延迟跨度 20 ms，对齐检查通过。
- 使用旧的真实拒绝报告与真实音频回放，确认无合格推荐时仍产生 WAV/MP3，并保留拒绝结论；没有把历史回放伪称为新的质量评估。

证据：`cache/validation/voice_acceptance_20261104_summary.json`。当前结果路径为 `runs/lhd_lv_zhou_shan_yi_chun_svc_manual_20261104/stages/06_mix/attempt_002/artifacts/final.mp3`；该路径是服务器运行资产，不在 Git 里，后续清理后可能不再存在。Seed-VC/RVC 的统一验收由回归测试覆盖，本次不声称重新完成这两条路线的整曲 GPU 推理。

---

# v1.0 发布前复核（2026-10-30）

本版纳入 Seed-VC 零样本/微调、SVC、RVC 及 2026-10-29 工程整理；`VERSION` 为 `v1.0`。README、使用说明、模型清单、仓库恢复和交付文档已同步，历史版本记录保留原日期和范围。

- 125 项自动测试重新执行通过。
- Seed-VC zero_shot / finetuned、杨坤 SVC、黄绮珊 RVC index_rate=0.5 / 0.75 五组预检重新通过。
- 对既有 `runs/project_delivery_validation_20261029/rvc_full` 重新运行 `verify_review.py`：12 个阶段、190 个交付文件、69.8787 秒音频、12 组分轨与 10 个非空 MIDI 均通过；分轨重构最大绝对误差 1.31717e-7。
- 150 个项目 Python/Shell 文件的 SHA256 与发布源码锁一致。本轮更新版本与文档，并移除一个实验脚本末尾多余空行（AST 不变），没有改动运行逻辑、重新训练或生成整首音乐；真实生成及训练入口验证见下方 2026-10-29 记录。
- 发布前检查源码语法、配置、模块入口和文档链接；核对四个子模块固定 commit；提交范围排除媒体、权重、训练数据、环境与缓存，并检查凭据模式和异常大文件。

本轮检查记录保存在服务器 `cache/publish_v1_0_20261030/`，包括 `tests.log`、`runtime_checks.json`、`existing_delivery.json`、`source_check.json` 和 `source_audit.json`。源代码可按 v1.0 的 Git commit 恢复，运行资产需另行备份。新机器全量安装与人工听感验收仍未覆盖。

---

# 2026-10-29 工程整理与交付验收

本节记录 2026-10-29 工程整理验收，相关代码已纳入 v1.0；下方更早章节保留为历史实验记录，历史路径未必仍存在。代码改动、使用方式和数据边界见 [交付指南](docs/21_delivery.md)与 [USAGE](USAGE.md)。

## 验收结果

| 检查 | 实际结果 |
|---|---|
| 自动测试 | 125 项通过；整理前 114 项，新增 11 项覆盖后端切换、资产校验、解释器与 FFprobe |
| 源码/配置/文档 | 119 个 Python、31 个 Shell、44 个配置、69 个 Markdown；324 个本地链接通过 |
| 环境与模型预检 | Seed-VC zero_shot / finetuned、SVC、RVC 0.5 / 0.75 五组通过 |
| 完整真实生成 | 黄绮珊 RVC +《穿越曙光》+ 管弦灵魂乐，从 00 至 11 共 12 阶段重新执行通过 |
| 成品检查 | 69.8787 秒，12 组音轨（10 个叶轨），10 个 MIDI 文件均非空；190 个交付文件检查通过 |
| 分轨重构 | 最大绝对误差 1.31717e-7，RMS 误差 4.57926e-9 |
| 续跑缓存 | 同一完整命令再次运行，12/12 阶段复用，无模型重推理 |
| 其它真实推理 | Seed-VC 两路线与原杨坤 SVC 各完成 6 秒推理，生成有效音频 |
| 跨后端复用 | 从 RVC 上游切换到杨坤 SVC，05–06 成功；原 RVC 私有参数被清除，SVC 使用单候选 |
| 训练入口 | Seed-VC / SVC / RVC 各实际训练 2 步，权重发生变化且 loss 有限；RVC 特征与索引阶段也通过 |
| 旧验证入口保护 | v0.1 验证器对模块化 run 提前退出，未产生或修改文件 |
| 清理后保留检查 | 7 个人物 profile 保留；228 个受保护文件核验；9,040 个数据文件大小/修改时间保持不变；139 个阶段清单哈希及 3,875 个输出路径/大小检查通过 |

完整验证使用现有黄绮珊 RVC 4000 步模型、index_rate=0.5、protect=0.33、候选种子42/43/44，不改已有模型和默认参数。SVC 跨后端验证用杨坤模型，只验证接口与运行，不作为黄绮珊音色质量对照。

训练是入口连通性验证，不是新的质量训练或模型选优：Seed-VC 第2步 loss=0.616986；SVC 第2步 G=72.199837、D=3.421398；RVC 第2步 G=65.269844、D=3.592915。未导出这批临时权重；验证后删除了新建的约9.80 GB训练检查点，保留训练配置、日志、结果和 checkpoint SHA256 回执。原有训练检查点均保留。

## 文件位置

完整新 run：`/mnt/devoversea_afs_2/liuhongda/LightMusic/runs/project_delivery_validation_20261029/rvc_full/`。

- 最终音频：`deliverables/final.mp3`、`deliverables/final.wav`。
- 专业评审：`deliverables/review/index.html`、`review/audio/`、`review/midi/`。
- 全部过程：`stages/00_prepare`～`stages/11_delivery`，当前 attempt 见 `stage_state.json`。
- SVC 切换测试：同一验证父目录下的 `svc_switch/`，只执行至06，不冒充完整交付。

验收证据位于 `/mnt/devoversea_afs_2/liuhongda/LightMusic/cache/project_cleanup_20261029/`：

- `tests_after.log`、`source_check.json`、`preflight.json`。
- `full_rvc.log`、`delivery_verification.json`、`cache_reuse.log`。
- `regression/regression.json`、三组 `training_*.log`、`training_*_checkpoint_receipt.json`。
- `cleanup_plan.json`、`cleanup_receipt.json`、`preservation.json`。
- `source_before.tar.gz`：修改前源码快照，包含当时尚未提交的接入改动。

清理旧冗余文件共 **1,588,523,519 字节（约1.59 GB / 1.48 GiB）**：已合并的分离模型下载分片、未完成的旧 Torch 下载分片、过期评审自测副本、17 个与正式歌曲逐字节相同的下载副本和4个操作系统元数据文件。没有删除原 `runs/`、`models/`、`data/` 下的业务数据；九组黄绮珊对照和 SVC 优化依赖继续可用。

## 验证范围

本轮确认当前服务器的工程功能、兼容性、数据完整性和交付文件可用。自动指标不证明主观音乐质量提升；没有新增人工盲听评分。新机器从零安装尚未独立验证，需要按环境/权重文档恢复资源并验收。

---

# RVC 黄绮珊接入验证（2026-10-29，v0.3 后续开发）

RVC v2 / 768 维内容编码器 / RMVPE / 48 kHz NSF，使用既有 base，无新环境或全局依赖安装。固定上游与资产哈希，独立训练与推理入口；使用方式见 [RVC 指南](docs/20_rvc.md)。当次接入尚未单独发布，现已纳入 v1.0。

沿用黄绮珊原 dataset 的歌曲组划分：训练52段416秒、验证8段64秒、测试5段40秒，排除20秒prompt。训练完整生成器与判别器，编码器和RMVPE冻结；20步连通检查后恢复到总计4000步。**本次直接使用4000步，不扫描检查点或参数；接口仍支持 `--checkpoint` 指定其他权重。** 推理固定index_rate=0.5、protect=0.33、8秒块/0.2秒重叠/0.5秒上下文；训练与推理均保留无声F0=0。

三组对照复用 Seed-VC finetuned 的全部00–04产物，哈希逐项相同；曲风分别为管弦灵魂乐、Funk/Soul、Mambo/大乐队爵士。Seed-VC继续使用已有黄绮珊1000步模型。两种方法都用42/43/44三候选及既有技术门槛/prompt评分自动推荐；以下使用原dataset/test五段未参与训练、索引、候选选择的参考，对推荐干人声独立计算。

| 歌曲 | Seed-VC 独立ECAPA | RVC 独立ECAPA | Seed-VC 音高±1半音 | RVC 音高±1半音 |
|---|---:|---:|---:|---:|
| 穿越曙光 | 0.624578 | 0.651737 | 100.0000% | 99.6169% |
| Last Dance | 0.632828 | 0.632311 | 99.6739% | 99.8915% |
| 绿洲 | 0.645801 | 0.651737 | 99.2327% | 99.6149% |

三首等权ECAPA：Seed-VC 0.634403，RVC 0.645262。仅说明这三组的嵌入相似度；Last Dance基本持平，不能据此声称RVC在整体听感上已胜出。音高比例以对齐后的有效配对片段为分母，覆盖率及逐参考结果见完整JSON。未收集人工盲听评分，原始参考存在有损来源和分离残留。

模型：`models/voices/huang_qi_shan/rvc/v001_20261029/voice.json`。训练：`runs/voice_training/huang_qi_shan_rvc_v001_20261029/`。独立对照指标与来源校验：`cache/rvc_integration_20261029/heldout_metrics/metrics.json`、`comparison_integrity.json`。

验证命令：`PATH=/opt/conda/bin:$PATH PYTHONPATH=src envs/separator/bin/python -m unittest discover -s tests`，114项通过；包含其他检查点可显式指定的测试。Seed-VC zero-shot、Seed-VC finetuned、原有SVC各完成6秒实际推理回归，原模型哈希不变；RVC权重/环境预检、全部新增README链接及脚本语法检查通过。

三组新 run 的05–11全部执行成功，00–04复用并校验原产物。最终MP3、WAV、分轨、MIDI和交付检查均完成：

- `runs/lhd_chuan_yue_shu_guang_orchestral_soul_huang_qi_shan_rvc_20261029/deliverables/final.mp3`
- `runs/lhd_last_dance_funk_soul_huang_qi_shan_rvc_20261029/deliverables/final.mp3`
- `runs/lhd_lv_zhou_mambo_big_band_huang_qi_shan_rvc_20261029/deliverables/final.mp3`

同目录 `final.wav` 与 `review/` 保留评审数据。本次未删除原有实验、Seed-VC/SVC权重或素材。

---

# so-vits-svc 接入验证（2026-10-28，v0.3 后续开发）

使用现有 `/opt/conda/bin/python`（base）完成 SVC 训练和推理，没有新增 SVC 环境。Seed-VC zero_shot / finetuned 接口保留。具体命令、权重与中间产物见 [SVC 使用说明](docs/18_so_vits_svc.md)。本节不是新版本发布记录。

杨坤训练数据沿用原有按歌曲分组的数据集：41 段 / 328 秒训练、6 段 / 48 秒验证、5 段 / 40 秒测试。完成 2 步检查及断点恢复至 1000 步；750 项非歌手生成器参数全部从预训练权重匹配加载，仅初始化歌手嵌入；生成器和判别器全参数训练，ContentVec 与 RMVPE 固定。训练、验证、导出四个阶段全部成功。

歌手 profile：`models/voices/yang_kun/so_vits_svc/v001_20261028/voice.json`。训练 run：`runs/voice_training/yang_kun_so_vits_svc_v001_20261028`。

整曲验证 run：`runs/lhd_bu_bai_de_ying_xiong_celtic_epic_yang_kun_svc_20261028`。与原 Seed-VC 1000 步版本共享哈希完全一致的 00–04 产物，使用《不败的英雄》、杨坤音色、凯尔特史诗风格；仅替换 05 的音色转换后端。05 保持输入 F0，不额外移调。

| 模型 | 同参考 ECAPA | 独立测试参考平均 ECAPA | 换声前后音高差 ±1 半音比例 |
| --- | ---: | ---: | ---: |
| Seed-VC 1000 步 | 0.821432471 | 0.599371600 | 98.0545% |
| so-vits-svc 1000 步 | 0.700481176 | 0.542442620 | 98.0620% |

以上统一使用 05 原始转换人声，报告在 SVC run 的 `comparison_raw/metrics.json`。同参考音频参与 Seed-VC 推理，但不参与 SVC 推理；独立测试参考是未参与训练或选模的另两首歌、5 段录音。这一次 Seed-VC 音色相似度更高，两者音高保持接近。ECAPA 不是身份百分比，也不是主观音质结论。

- 94 项回归测试通过：`PATH=/opt/conda/bin:$PATH PYTHONPATH=src envs/separator/bin/python -m unittest discover -s tests -q`。
- Seed-VC 两条路线的环境预检及真实 20 秒推理回归通过。
- ContentVec 同权重适配与独立函数参考实现在两段 CPU FP32 输入上的最大绝对差均为 0；复核脚本为 `scripts/verify_svc_contentvec.py`。此检查不代表不同 GPU 运行逐位相同。
- 最终 00–11 全部 succeeded，交付检查 passed；再次运行全部阶段可复用。
- 成品 128.198667 秒，包含 WAV/MP3、12 路音频、10 个非空 MIDI；检查 181 个交付文件，叶轨重建最大绝对误差 `1.379594323e-7`。
- 完整记录：SVC run 下 `svc_integration_validation.json`；最终音频：`deliverables/final.mp3`。主观状态仍为 `awaiting_human_review`。

# v0.3 发布验证（2026-10-28）

当前代码已撤回上一轮歌词检测与自动静音修复，保留 zero_shot、目标音色 finetuned、候选评估、分轨和 MIDI。新实例及命令见 [v0.3 实操](docs/17_v03_walkthrough.md)。下方旧日期记录保留历史数值；部分旧运行已按用户要求清理，不再作为当前下载入口。

发布前复核：78 项回归测试通过，零样本和微调两条路线的完整环境预检通过；12 个模块和两个换声入口的执行计划正确。41 份文档的 196 个本地链接、111 个 Bash 示例语法通过，96 个项目 Python/Shell 文件与源码锁一致。提交内容检查未发现模型、媒体、运行数据或临时认证文件。

本次整曲运行：`runs/lhd_bu_bai_de_ying_xiong_celtic_epic_yang_kun_finetuned_20261028`。使用《不败的英雄》、杨坤 0–20 秒参考、1000 步音色模型、凯尔特史诗风格、单候选 seed=42、30 步推理、自动选调、GPU 0，review/voice_check 开启。

| 检查 | 实测 |
| --- | --- |
| 回归测试 | 78 项通过 |
| 流程与交付 | 00–11 全部 succeeded；technical_validation=passed |
| 自动选调 | 推荐/采用 -2 半音；生成实测中位 -1.982717，pitch_adherence=verified |
| 最终音色 ECAPA | 0.821394563（10 阶段对齐干声，同推理参考） |
| 换声音高保持 | voice_conversion.pitch 中 ±1 半音比例 98.0545% |
| 成品 | 128.198667 秒；48 kHz 立体声 WAV/192 kbps MP3 |
| 评审数据 | 12 路音频（10 条叶轨）、10 项 MIDI，无空主 MIDI |
| MP3 SHA256 | `9cef2684c9296981e91c5c2083056e913114f0eeb30a2d3899bb717883e15c52` |

05 原始干声 ECAPA 为 0.821432471，10 的对齐后干声为上表值，口径不同不应混用。`pitch_adherence.voice_conversion` 与独立 `voice_conversion.pitch` 各自运行 F0 评估，分别为 98.2490% 和 98.0545%。主观状态仍为 awaiting_human_review，未声称歌词或曲风已通过听评。

模型 profile 为 `models/voices/yang_kun/seed_vc/catalog_v001_20261027/voice.json`，selected_step=1000、validation_status=unverified_user_selected。主权重 SHA256 为 `292cae9459eba3fad2905beec480857d5d3f57d818c3ee2a06f21edcc3a7674a`；按用户指定使用该模型，不代表独立模型选优。源素材、参考片段、原有成品和权重校验保持一致。

上一轮三个歌词验证运行及对应本地报告已删除。当前整曲生成及交付保留在上述目录；媒体、训练数据与模型不进入 Git。

# 2026-10-27 音色方案收敛

测试与实际整曲验证见[三候选验证记录](docs/16_voice_convergence_validation.md)，使用指南见[两条入口和结果路径](docs/15_voice_candidates.md)。

# 实际验证记录


## 2026-10-23：v0.2 Bossa Nova / Samba Jazz 使用示例

发布前复核：对 `runs/lhd_test_modular` 的独立交付检查通过；45 项回归测试和完整环境预检通过；实操手册的 22 个 Bash 代码块通过语法检查，12 个独立模块命令的 `--plan` 均对应正确阶段；19 个示例绝对路径和 105 个本地 Markdown 链接存在；79 个项目源码文件与代码锁一致。新增 Bossa Nova 任务配置与本次完整运行保存的请求和模块设置一致。提交候选仅含源码、文档、配置、测试、演示来源元数据及两个固定子模块，不含媒体、模型、运行目录或临时认证文件。

运行 `runs/lhd_test_modular` 使用孙燕姿 0–16 秒歌声参考、《秋意浓》及 upbeat bossa nova and samba jazz 风格，seed=42、30 步、GPU 0、review=true。00–11 全部 succeeded，运行 completed；可复制命令和逐阶段路径见 [实操手册](docs/11_modular_walkthrough.md)。

- 实际选调 -2 半音，Am → Gm，可信度 medium。生成音频对齐后的音高变化中位数 -2.253262 半音，目标 ±1 半音内比例 84.9638%；换声变化中位数 +0.012660 半音，±1 半音比例 99.7955%，两项均通过当前工程规则。
- 最终长度 397.638667 秒，48 kHz 立体声 WAV / 192 kbps MP3；12 条音轨、10 个主 MIDI 均已生成，没有空主 MIDI。
- 交付检查通过，167 个评审文件，叶轨相加重建最大绝对误差约 `5.01957e-8`。音色、风格、歌词完整性、演唱自然度与逐音转谱准确性仍为 awaiting_human_review。
- 原曲/成品 LUFS 为 -14.74 / -17.51，成品真峰值 -1.10 dBTP。自动速度估计均约 152 BPM；这些描述性数值不构成曲风或音色相似度评分。DTW source_coverage=1.0 不等于歌词/旋律 100% 保留。


## 2026-10-23：双向选调 v2 与降调版完整验证

新运行：`runs/20261023_pitch_v2_qiu_yi_nong_sun_yanzi`。使用现有《秋意浓》、孙燕姿 0–16 秒歌声参考、Synthwave / Dance-pop 风格，seed=42、30 步、GPU 0、review=true。00–11 全部成功；最终长度 393.318667 秒，WAV 与 MP3 均交付。历史运行只用于读取对照数据，没有改写其产物。

### 真实数据与已知量对照

| 数据 | 统计推荐 | 实际采用 | 结论 |
| --- | ---: | ---: | --- |
| 《秋意浓》＋孙燕姿歌声，新跑 00–02 | -2 | -2 | medium；Am → Gm；方向重采样支持率 0.71875 |
| 《喜欢你》＋同一参考，历史原始 F0 回放 | -1 | 0 | low；方向支持率 0.5390625，不满足默认 0.60，保留原调并标记 ambiguous_reference |
| 两首歌源 F0 的人工参考 -3 / 0 / +3 | 分别 -3 / 0 / +3 | 与已知量全部一致 | 6 个对照通过；这是人工 F0 对照，不是新增真实演唱 |

《秋意浓》参考有效有声 11.43 秒，4 个可用时间块。精确幅度仍有不确定性：±1 半音稳定率约 0.4922，报告保留所有候选和替代值；中等可信度不代表已测出完整歌唱音域。默认评分从原调约 2.4863 改善到 -2 的约 1.3027。

原谱与移调谱逐事件检查了 258 个人声音符、127 个器乐音符：全部精确下降 2 半音，起点、时值、速度和节拍不变，调号及和弦同步变化。移调 MIDI 另用 pretty_midi 解析核对音符及绝对时间，通过；原生 MIDI 导出不依赖 control 环境安装 mido。

### 音频实测

10 的正式 `pitch_adherence.json` 标记 verified：

- 原曲→新生成歌声：相对轮廓 DTW 后，1104 个源有声片段的中位移调量 **-2.14053 半音**；相对要求 -2 的 ±1 半音比例 75.634%，差值的中位绝对偏差 0.35362 半音。
- 换声前→延迟校正后的换声人声：1146 个共同时段，中位变化 **+0.01344 半音**，99.738% 的比较值在 ±1 半音内。没有额外施加隐藏移调。
- 真实反例检查：旧原调版实测 -0.22381，按原调判定通过，故意按 -2 验收则 needs_review；把新降调版故意按 0 验收也 needs_review。
- 独立 pYIN 在原曲、生成歌声、换声歌声各取 55–67 秒和 155–167 秒，与各自 RMVPE 同时间戳比较。六组音高差绝对值中位数约 0.086–0.188 半音，±1 半音比例约 88.9%–97.9%。这只是同一音频的双方法抽查，不是按相同秒数对齐原曲和成品。

原谱与原曲 F0 的约 +12 半音差异仍会报告为 octave_offset_detected；没有据此擅自再降一八度。生成后实测支持相对 -2 的控制生效，但不保证所有音符、歌词和结构完全正确。

### 完整交付与代码检查

交付校验通过：12 条评审音轨、10 个主 MIDI，均无空主 MIDI；167 个评审文件哈希、ZIP 内容、HTML 链接检查通过，叶轨相加重建最大绝对误差约 `1.5232e-7`。02 的报告、CSV、ABC、输入谱 MIDI、八度检查，以及 10 的音高核验同时进入主交付、`review/pitch_adaptation` 和 MIDI ZIP。

45 项回归测试全部通过（原 33 项 + 新 12 项）。覆盖升/降/0、讲话与未知参考、参考不足或不稳定、手动覆盖、安静歌声、非有限值、孤立八度尖峰、参数范围、多个参考、八度识别、错误移调检测和 MIDI 事件/时间往返。完整测试应使用已有 separator 环境；control 环境不含评审测试所需 mido。另完成 66 个 Python 文件语法、79 个代码锁文件哈希、23 个文档 Bash 示例语法检查。

```bash
cd /mnt/devoversea_afs_2/liuhongda/LightMusic
PATH="/opt/conda/bin:$PATH" PYTHONPATH=src envs/separator/bin/python -m unittest discover -s tests -v
```

可复核证据：新运行 `deliverables/pitch_report.html`、`pitch_adherence.json`、`delivery_validation.json`；回放位于 `runs/20261023_pitch_v2_replay_qiu/selection_replay.json` 和 `runs/20261023_pitch_v2_replay_xi/selection_replay.json`；额外原谱/MIDI、反例、pYIN 检查及测试日志保存在 `cache/pitch_v2_backup_20261023/`。新算法与阈值见 [双向选调说明](docs/10_bidirectional_pitch.md)。

完整续跑再次验证：00–11 共 12 阶段全部复用，未新建 attempt，最终状态仍为 completed，发布链接指向本次已验证交付。日志见 `cache/pitch_v2_backup_20261023/resume.log`。

自动核验不替代专业试听。短参考的推荐幅度、孙燕姿音色相似度、合成自然度和成品转谱准确性仍需人工评审。


## 2026-10-23：模块化重构整首验证

基于 v0.1（`83819b5`）拆为 12 个独立模块，当前服务器工作分支 `codex/modular-baseline`。没有使用旧运行的生成缓存替代本次推理：新建 `runs/20261023_modular_qiu_yi_nong_sun_yanzi_validation`，使用孙燕姿歌声 0–16 秒、完整《秋意浓》、Synthwave / Dance-pop 风格、auto 移调、seed 42、30 步、GPU 0。

实际验证分三次完成：先通过 `scripts/00_prepare/run.sh` 独立准备输入；再从 01 跑到 `--until 06_mix`，状态为 partial；最后 `--from 07_stem_separation` 复用已验证的 00–06，完成成品分轨、成品转谱、MIDI、评估与交付。所有 12 个模块均成功。

| 检查 | 实测结果 |
| --- | --- |
| 单元与集成测试 | 33 项通过，覆盖损坏拒绝、参数/源码/契约变更、失败重试、锁、原子发布、保留人工评分、零移调直通等 |
| 完整交付 | 396.998667 秒，48 kHz 立体声，24-bit WAV / 192 kbps MP3 |
| 模块契约 | 12 个模块均保留 inputs/config/command/process.log/checks/outputs 清单 |
| 独立评审文件检查 | 157 个文件；所有模块输出哈希也通过 |
| 分轨 / MIDI | 12 条 WAV（10 条叶轨可相加）、10 个主 MIDI；没有空主 MIDI |
| 重建最大绝对误差 | `1.4761553757125512e-07`，包含残差，不代表分离准确率 |
| MIDI 主唱 / 合并编曲音符数 | 795 / 10240 |
| 单模块入口 | 09 子目录入口通过 --force 独立重新转写 MIDI，生成 attempt_002；之前的生成、换声和分轨均复用 |
| 再次完整续跑 | 12 个模块全部 `[reuse]`，没有新建任何 attempt |
| 历史兼容 | 旧《喜欢你》122 个评审文件通过新版验证器；旧运行未改写 |
| 基础交付分支 | 在无 mido 的 control 环境中通过 `review=false` 验证；音频单测也覆盖基础交付 |
| 源码锁 | 75 个 Python / Shell 文件与当前锁和交付 provenance 对应 |

原曲准备数据、乐谱、YuE2 音频、分离人声与伴奏、最终 WAV / MP3 等与 v0.1 对照。13 个主要产物中 11 个文件哈希完全相同；另外两份浮点 WAV 容器字节不同，但解码后所有采样值完全相同，最大误差 0。最终 WAV SHA256 为 `2fae3f11a08649180c70b18b981cb4fc1b7bf20ab743ce0239eb6d5f342a1843`，MP3 为 `56f569b81ffe4f6c7c39a574da1f9579491a64d398320300a114180726838247`。本次重构保持默认音频结果。

验证命令：

```bash
export PATH="/opt/conda/bin:$PATH" PYTHONPATH=src
envs/separator/bin/python -m unittest discover -s tests -v
envs/separator/bin/python scripts/verify_review.py \
  runs/20261023_modular_qiu_yi_nong_sun_yanzi_validation \
  --output cache/modularization_backup_20261023/modular_verification.json
```

证据保存在 `cache/modularization_backup_20261023/`：`tests_final.log`、`baseline_comparison.json`、`modular_verification.json`、`legacy_verification.json`、`final_report.json`。源码修改前备份为同目录 `code_before.tar.gz`。各次执行记录在运行目录的 `executions/`。

自动检查确认可执行、文件完整、时轴和数值有效，不代替专业听评。此前 v0.1 的歌词识别异常与听感待验收结论仍然适用；本次没有重新做 Whisper/CAMPPlus 诊断，也没有宣称提升音乐质量。模块接口和使用方式见 [模块化说明](docs/09_modular_pipeline.md)。

## 2026-10-23：v0.1 上传前复核

本次复核使用服务器当前代码和已经完成的结果，没有重新运行音乐生成。`PYTHONPATH=src envs/separator/bin/python -m unittest discover -s tests -v` 的 **22 项测试全部通过**；`bash scripts/run_baseline.sh --preflight` 通过，包括新增评审模型的文件大小、SHA256 及依赖导入检查。

测试覆盖歌词时间戳、长曲生成预算、音频对齐与重采样、WAV / MP3 输出和失败保护、缓存损坏恢复、谱面移调、混音后分轨重建，以及 MIDI 的绝对时间、重复音、静音、鼓通道和非法音符拒绝。

对用户已生成的《喜欢你》Bossa Nova / Samba Jazz 版本执行独立验证：

```bash
envs/separator/bin/python scripts/verify_review.py \
  runs/20261022_111548_xi_huan_ni_bossa_nova_sun_yanzi_auto_review_a714d5 \
  --output cache/publish_v0.1_20261023/xi_huan_ni_verification.json
```

输入为 BEYOND《喜欢你》，歌词提示语言为粤语，参考为孙燕姿歌声前 16 秒；`seed=42`、30 步、GPU 0、`--transpose auto --review`。自动选择为 0 半音（C → C）。所有生成及评审阶段已完成，结果如下：

| 检查项 | 实测结果 |
| --- | --- |
| 成品时长 | 269.838667 秒 |
| WAV / MP3 | 48 kHz、立体声；24-bit WAV / 192 kbps MP3 |
| 评审文件 | 122 个文件通过哈希与完整性检查 |
| 评审音轨 | 12 条 48 kHz 立体声 FLOAT 音轨；其中 10 条为可相加的叶轨 |
| 重建最大绝对误差 / RMS 误差 | `1.1428164725657552e-7` / `5.2050908815840604e-9` |
| 主 MIDI 文件 | 10 个，音符数和时间范围通过检查，没有空轨 |
| MIDI 示例音符数（2026-10-30 复核） | 主唱 175、背景人声 164、合并编曲 1777 |
| 最终 WAV SHA256 | `f989d6c930c7efc395a730d826fdd13970ae7e32092639e3c0475416805a7b3e` |
| 最终 MP3 SHA256 | `e0872bee0e4e054da094026fcbffbb736afc144b51b5966bd5557eeb418edba5` |

还检查了 ZIP 内容、页面链接、阶段完成状态和音轨数值。重建误差包含残差轨，不能解释为分离准确率。MIDI 是音频转录估计，不是原生制作工程；背景人声、乐器分配、节奏和音高仍需人工校对。本次未对《喜欢你》运行额外 Whisper / CAMPPlus 诊断，也未进行人工听感验收，不能据此确认粤语发音、歌词忠实度或参考音色相似度达标。

## 2026-10-22：成品分轨与 MIDI 的整首验证

完整运行：`runs/20261022_101113_qiu_yi_nong_synthwave_dance_sun_yanzi_review_910315`。输入《秋意浓》，参考孙燕姿歌声 0～16 秒，目标 Synthwave / Dance-pop，`seed=42`、30 步、`--transpose auto --review`；自动选择 0 半音（Am → Am）。

结果为 396.998667 秒、48 kHz 立体声 24-bit WAV，以及 192 kbps MP3。主流程加评审共 13 个阶段完成。新增的 `07_review_stems`、`08_final_transcribe`、`09_review_midi`、`10_review_package` 分别生成转换后分轨、成品完整转谱、各声部 MIDI 和专业评审包。

独立验证通过 122 个评审文件，含 12 条音轨、10 个主 MIDI 文件，合并编曲 10240 个音符。叶轨与残差相加后的最大绝对误差为 `1.4761553757125512e-7`，RMS 误差为 `6.22090207119758e-9`。音轨总和一致不意味着分离没有串音；吉他和钢琴等低能量轨仍可能主要是残留。

最终 WAV SHA256：`2fae3f11a08649180c70b18b981cb4fc1b7bf20ab743ce0239eb6d5f342a1843`；MP3 SHA256：`56f569b81ffe4f6c7c39a574da1f9579491a64d398320300a114180726838247`。完整交付约 2.9 GiB，音频和 MIDI 保留在服务器，不上传 Git。

附加诊断中，换声前后共同有声帧的绝对音高差中位数为 8.35 cents，99.27% 在 100 cents 内。CAMPPlus 与参考的余弦相似度由 0.343 变为 0.785，但该编码器也由 Seed-VC 使用，不是独立音色评价。

**歌词识别仍需重点复核。** Whisper 的原始 CER 为换声前 255.14%、换声后 449.07%，并标记 `high_asr_error_requires_listening`。识别中的插入和重复可使 CER 超过 100%；该值不能当作实际漏词比例，也不能据此认定发音或歌词已达标。人工听音与专业乐谱校对仍待完成。

## 历史记录说明

以下记录对应早期代码与环境，不含当前全部评审阶段。所列旧运行、`demo_verified` 和 `sun_yanzi_transposed_verified` 便捷链接已经清理；编号、哈希和当时的测量结果仅作为历史记录，不能当作现存下载入口。当前结果以以上完整运行和实际服务器文件为准。

## 2026-10-22：孙燕姿参考音色《落叶归根》升调

完整运行：`runs/20261022_022204_luo_ye_gui_gen_sun_yanzi_pitch_adapted_15e6f1`；便捷入口：`runs/sun_yanzi_transposed_verified`。输入、曲风、seed 42、30 步换声和 16 秒参考均与旧版 `20261021_112422_luo_ye_gui_gen_rock_jazz_sun_yanzi_d0d44c` 一致；新增 `--transpose auto`。

自动选调基于分离后的原曲人声与参考歌声，选择 +3 个半音（Ab → B）。12 项测试通过，覆盖跨小节连音、跨八度临时变音、调号、和弦及转位、变拍、音域越界、低音匹配与高音约束，以及原有音频和缓存测试。测试命令：`PYTHONPATH=src envs/control/bin/python -m unittest discover -s tests -v`。

实际 9 阶段全部成功，耗时合计 262.84 秒；整曲 307.278667 秒、48 kHz、立体声、PCM 24 bit，峰值工程估计 −1.10 dBTP，生成无截断。最终 WAV SHA256：`d7ec38201b8830b7e38f033c97712384eba6c571cb6a5c28cfd0b1b9f838607b`。MP3 已完整解码检查。

原始转谱与旧版哈希一致；移调后逐事件检查了 372 个人声音符、99 个器乐音符，全部升 3 个半音，起点、时值、拍号和速度不变。原谱、移调谱和选调依据均随结果交付。

RMVPE 实测换声前全曲中位音高 236.75 → 282.63 Hz（约 +3.07 个半音）；最终人声 30–60 秒中位音高 165.21 → 206.28 Hz。独立 pYIN 的 40–56 秒检查为 164.74 → 205.17 Hz。新版换声前后共同有声帧中绝对音高差中位数 10.01 cents，99.19% 不超过 100 cents。新旧重新演唱的时长不同，统计差异不能解释为每个音符精确移调量。

音色自然度和粗糙程度尚未人工试听验收。前奏 0–30 秒换声前没有达到分析门限的有声帧，换声后约 2 秒，提示可能仍有额外声响；此项未通过升调修复。当前 16 秒参考只支持样本音区估计，不代表歌手完整音域。

验收入口：新旧试听对照（历史路径：`runs/sun_yanzi_transposed_verified/deliverables/pitch_comparison/listen.html`）、详细报告（历史路径：`runs/sun_yanzi_transposed_verified/deliverables/report.md`）。独立复核脚本为 `scripts/verify_transposition.py`；结果及窗口统计保存在该运行的 `deliverables/pitch_comparison/`。

## 2026-10-21：首次完整演示记录

验证日期：2026-10-21。成功运行目录：`runs/20261021_100959_tonight_awake_folk_df5b52`，便捷入口：`runs/demo_verified`。

## 端到端执行

执行命令：`bash scripts/run_baseline.sh --demo`。这次运行的六个阶段均从输入开始执行成功，没有复用之前试运行的模型结果。其后另行执行 `--resume` 检查缓存恢复。

| 阶段 | 耗时秒，包含进程启动与模型加载 |
| --- | ---: |
| 输入准备 | 1.34 |
| 整首旋律转录 | 26.83 |
| YuE2 换风格 | 82.69 |
| 人声伴奏分离 | 18.25 |
| 整首参考音色转换 | 27.82 |
| 对齐与混音 | 10.20 |
| 合计 | 167.13 |

输入为 203.48 秒的官方 AI 生成歌曲及配套歌词；输出为 204.718667 秒。目标参考为公开 LibriSpeech 语音，不是用户目标人物。

最终音频：48 kHz、2 声道、PCM 24 bit，9,826,496 帧。文件 SHA256：`b6361d76669a643b7f83cfa39391416a6a072afc91cf3cbe03362559730c6588`。

YuE2 的 `abc` 和 `semantic` 截断标记均为 false。换声输出相对分离人声短 11.56 ms，混音时补齐尾部；三个对齐窗口估计延迟为 10 / 0 / 0 ms，中位数为 0，没有施加额外固定平移，也没有对整首进行拉伸。

最终峰值的 4 倍过采样工程估计为 −1.10 dBTP，无越界采样或非有限数值。所有音频可解码且非空。具体数值在 `deliverables/checks.json`；这不是认证级真峰值测量。

## 额外检查

六项针对歌词重复时间戳、重采样时间点、固定延迟恢复、混音峰值和时长、缓存损坏重建、失败状态处理的测试均通过。测试命令：`PYTHONPATH=src envs/control/bin/python -m pytest tests -q`。

20 秒换声探针也已执行，产物在 `runs/probes/seed_20s/`，输出 19.992381 秒。Seed-VC 的有效参数已核对，未发现缺失或尺寸不匹配的可训练参数；上游日志中的跳过项属于未使用的输出分支和位置缓存，详情在 `configs/seed_checkpoint_audit.json`。

整首音高、ASR 和音色诊断由 `scripts/verify_result.py` 执行，结果在 `deliverables/verification.json`。音色诊断使用了换声模型也在使用的 CAMPPlus，不能作为独立测评。

实测音高绝对差中位数为 8.56 cents；共同有声帧中 91.91% 的差异不超过 100 cents，7.44% 超过 600 cents，后者需要试听复核，也可能包含音高估计的倍频误差。CAMPPlus 与参考录音的平均余弦相似度由 0.077 提升到 0.585。

**歌词识别没有通过质量验收。** Whisper-small 相对输入歌词的原始字符错误率为换声前 83.80%、换声后 62.28%。识别文本存在漏识别、同音字和简繁体混用，因此不能将该比例等同于实际漏词比例；应听 `restyled.flac` 和 `final.wav` 逐段核对。报告已将高 ASR 误差和音高异常列为待试听项，没有将这些结果包装为听感合格。

## 实测环境

所有环境为 Python 3.11.13。YuE2 使用 Torch 2.10.0+cu128 / Transformers 4.57.6；转录使用 Torch 2.8.0+cu128 / Transformers 4.45.2；换声使用 Torch 2.8.0+cu128 / Transformers 4.46.3；分离使用 audio-separator 0.30.2 / Torch 2.8.0+cu128。

SheetSage2 使用当前固定版本的 `default` preset，由 FFmpeg 8.0 命令行解码；未采用要求 FFmpeg 6 共享库的 `paper` preset。分离使用 PyTorch CUDA；日志里的 ONNX CPU 提示不代表 BS-RoFormer 在 CPU 执行。

精确环境和上游 commit 在 `configs/environments.lock.json`，各环境局部安装清单为 `configs/*.installed.txt`；模型 revision 和下载后计算的 SHA256 在相应 lock 文件中。上游仓库没有修改。

## 验收边界

首次演示验证了整首技术链路、输出格式、时长和对齐，以及缓存恢复。当时没有进行人工听感验收，也未验证用户目标人物的参考录音或商业歌曲输入；后续歌曲验证见本页前文。所有技术记录均不能据此宣称目标音色、自然度和曲风达到生产要求。

建议按 `USAGE.md` 中的试听顺序，重点听主副歌、高音、间奏前后及结尾。首次演示曾通过 `runs/demo_verified` 验收；该旧入口已清理，现有结果和上传前检查见本页前文。

## 2026-10-28 杨坤SVC优化回归

97项单元测试通过；12份整曲比较的WAV/MP3与音频指标校验通过。正式run `runs/lhd_yang_kun_svc_optimized_validation_20261028` 复用00–04并执行05–11完成，182项交付文件检查、分轨重建与MIDI非空检查通过。Seed-VC两条原接口实际音频回归成功；原模型SHA256保持匹配。确定性CuDNN下实验/正式SVC适配器输出一致，普通跨进程GPU运行不要求逐位一致。技术结果及限制见 [SVC优化报告](docs/19_svc_optimization.md)。
