# 版本记录

## 未发布

- 整理 GitHub 文档入口：英文/中文 README 对齐七种后端、九条路线，补充零样本总览、文档索引、原编曲公开模板、兼容边界与候选提交检查说明。

- 05 新增 Vevo2 FM-only 零样本路线：现有 base + 项目专用补充依赖，进程内兼容补丁，固定官方 32 步；保留原调和主唱路由，24 秒分块避免 Whisper 截断，校验严格权重加载及完整时间线。

- 05 新增 SoulX-Singer-SVC 零样本后端：复用 base，固定官方 32 步 / CFG 3，隔离适配 Transformers 4.57 非因果 attention，记录严格权重加载、F0 时间轴及分块覆盖。
- 05 新增 YingMusic-SVC 零样本后端：复用 base、固定官方 100 步，使用独立进程和本地固定权重；检查参数完整加载、参考窗口及混音前时长，记录分块、耗时和显存。

- 项目统一命名为 LightMusic，仓库地址更新为 ModelTC/LightMusic；原 v2.0 开发分支改名为 main，项目版本仍为 v2.0。
- README.md 使用英文，README_CN.md 提供中文说明；同步部署文档、示例目录名和试听页面标题。
- 04 对总人声分别运行 anvuew、Frazer Karaoke BS-RoFormer，等权平均得到主唱，05 转换主唱，06 混回原音色伴唱。
- 原编曲模式在分离后统一移调，主唱采用 Rubber Band R3 离线共振峰保留处理。生成模式继续使用移调谱面。交付分别保留伴唱与纯乐器轨。

## v2.0 — 2026-11-20

### English release summary

- Add end-to-end Seed-VC V1 LoRA adaptation: Attention+FFN rank 16, explicit training, audited checkpoint import/resume, validation/test separation, immutable exports, and stage-05 inference.
- Reject empty CLI values and invalid validation windows before starting attempts; test audits use an already selected, hash-verified validation checkpoint.
- Keep environments and caches inside the project and package native LoRA changes as a verified patch against the pinned Seed-VC revision.
- Update the deployment skill and the 13-step LoRA guide; add portable task examples, source/publication checks, and lightweight GitHub Actions CI.
- Preserve Seed-VC zero-shot/full fine-tuning, SVC, RVC, Fish Diffusion, and the staged music-generation workflow. No model weights or user audio are bundled.

### 本版变更

- 接入 Seed-VC V1 Attention+FFN rank 16 LoRA 的独立训练、断点恢复、验证、导出及 05→06 推理；原生修改通过固定版本补丁分发。
- 项目环境与缓存归入项目目录，补全当前部署与六条换声路线说明。
- 提前拒绝空 CLI 参数和缺失文件；test 只审核 validation 已选定的权重，支持自动读取同一训练身份最近一次成功选择，校验报告与权重哈希。前置错误不产生失败 attempt。
- 配置生成增加只读 --plan、验证步数/种子参数、音频窗口边界检查。
- 新增 LoRA 13 步手册、工作流回归、Git 索引发布检查及轻量 GitHub CI；历史环境快照保持原样。

验证：301 项完整 CPU 回归、27 项轻量 CI 检查、源码/文档检查及已有 LoRA 数据和导出包的只读兼容性检查通过。另完成一轮 V1 zero-shot 00–06 整曲生成，输出 253.60 秒，并核对音频解码与下载哈希。本次发布不重新训练模型，也不宣称完成主观试听验收。详见 [VALIDATION](VALIDATION.md)。

## v1.2 — 2026-11-05

### English release summary

Modular music restyling and voice conversion with reproducible singer training and a new Fish Diffusion backend.

- Add an independent Fish Diffusion pipeline for asset setup, configuration generation, dataset preparation, feature extraction, training, validation, export, and stage-05 inference.
- Run Fish training and inference in the existing base Python, using a pinned upstream revision, verified compatibility patches, ContentVec, Parselmouth, and NSF-HiFiGAN.
- Include the validated 5,000-step training recipe: update the acoustic backbone and speaker embedding, apply training-only pitch augmentation, and use PLMS inference with chunked audio.
- Preserve Seed-VC zero-shot and fine-tuned conversion, so-vits-svc, RVC, and the modular 00–11 workflow. Fish is a trained singer-model route, not reference-audio zero-shot conversion.
- Refresh the deployment skill, model download instructions, and step-by-step examples with explicit inputs, output paths, and optional full-song comparison.
- Retain generated audio for review when quality checks fail. Keep model weights, recordings, training datasets, and generated media outside Git.

### 本版变更与验证范围

新增 Fish 训练五阶段和独立推理/验证脚本，统一接入已有 05 候选及 06 混音。配置由用户通过脚本显式创建，路径按项目根目录解析；不要求改动主流程 00。优化方案与早期 1000 步实验分别记录，5000 步是本项目验证过的示例，不是对任意歌手的质量保证。

真实验证使用单依纯原始录音重新分离所得的 96 段训练人声（719.273 秒），完成 5000 步训练及《绿洲》05→06；模型训练与推理使用 `/opt/conda/bin/python`。最终音频 257.3986875 秒，同参考 ECAPA 为 0.7619887590，音高误差不超过一半音的比例为 98.1959%。这些是自动诊断，未声称人工听感验收或 Fish 07–11 新一轮整流程验证。

发布前回归、当前服务器依赖状态和实际验证证据见 [VALIDATION.md](VALIDATION.md)。新用户从 [部署 Skill](skill/SKILL.md) 开始，Fish 逐步操作见 [手动实操](docs/24_fish_diffusion_manual.md)。

## v1.1 — 2026-11-04

### English release summary

Modular music generation with reproducible voice training, portable configuration and reviewable audio output.

- Add a deployment skill covering model weights, environment setup, singer training and the 00–06 generation workflow.
- Run pitch/separation, YuE2, voice conversion and singer training in the existing base Python; retain the established SheetSage2/control environment boundaries.
- Generate fresh dataset, training and inference configurations through dedicated shell entrypoints with project-relative paths and source provenance.
- Unify Seed-VC, so-vits-svc and RVC alignment/quality assessment. Preserve generated vocals and mixes when quality checks fail, while distinguishing selected output from a qualified recommendation.
- Keep model, dataset and artifact integrity checks, and exclude local audio, training data and credentials from the source release.

### 本版变更

纳入 v1.0 后已验证的 base 运行适配、Seed-VC/RVC 路径迁移处理、参考主唱分离脚本、三路线配置生成与预检入口，以及统一音色验收修复。SVC 的历史训练 filelist 仍可能含执行时绝对路径；01 仍使用 sheetsage2 环境，未宣称所有解释器或历史训练状态已完全统一。

05 的执行成功与质量验收分开：合格者参与推荐；无合格候选时保留默认输出并允许 06/11 继续，报告待复核。损坏文件、模型身份不符或没有生成可读取音频仍按执行错误处理。更完整的用户部署入口位于 [skill/SKILL.md](skill/SKILL.md)。

发布验证与实际环境限制见 [VALIDATION.md](VALIDATION.md)。本次不重新训练、改变人物模型或重新生成整首歌曲。

## v1.0 — 2026-10-30

将 Seed-VC 零样本/微调、so-vits-svc、RVC 和工程交付整理统一纳入 `v1.0` 分支；保留 00–11 模块、双向选调、WAV/MP3、分轨/MIDI 和多候选技术推荐。四个上游仓库以子模块固定 commit，模型、输入素材和生成结果仍是服务器资产。

### 工程整理

- 统一三种音色 profile 的资产校验和后端解释器选择；切换后端时清除旧后端私有参数、候选种子和 profile，继续校验用户显式设置。
- 预检补充 ffprobe；新增只读源码、配置、脚本和文档链接检查入口 `scripts/check_project.py`。
- v0.1 旧验证器移入 `scripts/legacy/`，保留兼容入口并拒绝修改模块化运行；00–11 交付继续使用 `verify_review.py`。
- 重写当前入口、架构、契约、环境、运行与评估说明；历史文档留档，补充交付验收、资源边界和当前权重路径。
- 增加独立的 RVC index_rate=0.75 预设；不改变现有 0.5 默认值。
- 环境记录支持独立输出目录，并记录 base 及四个上游版本；保留原有环境指纹文件，避免仅记录环境就触发重新生成。

验证与清理结果见 [VALIDATION.md](VALIDATION.md)。

### RVC 接入

- 新增 RVC v2 / RMVPE / 48 kHz 歌手模型，独立准备、特征、训练、索引、验证、导出六阶段；使用既有 base 环境。
- 新增固定资产锁、训练集检索来源检查和正式 05 转换入口，保留 Seed-VC 两条路线与 SVC。
- 黄绮珊本次验证固定 4000 步权重与 index_rate=0.5，不扫描检查点或推理参数；接口仍允许显式指定其他检查点。
- 《穿越曙光》《Last Dance》《绿洲》复用已有 Seed-VC finetuned 的 00–04 产物，仅更换音色转换；详细命令见 [RVC 指南](docs/20_rvc.md)。

### so-vits-svc 接入

- 新增 SVC 4.1 歌手训练、验证、导出与 05 转换后端，保留 Seed-VC 两条路线。
- 复用已有 base；ContentVec 权重通过 Transformers 严格映射，避免安装旧 fairseq。
- 新增固定权重锁、单候选技术评估、00–04 复用工具和具体使用指南。

## v0.3 — 2026-10-28

保留零样本 training-free 和目标音色通用微调两条独立路线，沿用 00–11 模块与原有歌词输入、双向选调、分轨/MIDI 交付。

- 新增 Seed-VC 目标音色数据准备、核心网络全参微调、断点续训、独立对照验证及版本导出；歌手模型可用于不同歌曲。
- 05 提供 `zero_shot/run.sh` 和 `finetuned/run.sh`。微调默认生成三个推理候选，技术合格后按 ECAPA 推荐；支持 1–8 个候选及显式种子。零样本保持单结果。
- 06/11 保存各候选混音和指标；后续分轨、MIDI 处理推荐版本。缺失模型或无合格候选时明确失败，不静默降级。
- 保留 /data 与 /mnt/afs_f 路径别名兼容、输入/模型/代码哈希和 attempt 记录。补齐训练与评估模型资产说明。
- 不发布已撤回的单曲伪标签适配、歌词 ASR 门禁或自动静音修复。
- 新增杨坤 1000 步微调＋《不败的英雄》＋凯尔特史诗的任务配置和 [逐步实操](docs/17_v03_walkthrough.md)，同步版本、恢复指南及历史目录状态。

验证：78 项测试通过；上述任务 00–11 完整执行并通过交付检查，128.198667 秒，12 路音频分轨和 10 项 MIDI，ECAPA 0.821395。音色模型为用户指定的 1000 步 checkpoint，分数为同提示参考诊断，听感仍待人工验收。详情见 [验证记录](VALIDATION.md)。

## v0.2 — 2026-10-23

将整条 baseline 拆分为可独立执行和检查的 12 个模块，并完善双向音区适配。主要入口和原有整曲生成命令保持兼容。

- `scripts/00_prepare`～`scripts/11_delivery` 对应准备、原曲转谱、选调、风格生成、人声分离、换声、混音、成品分轨、成品转谱、分轨 MIDI、评估和交付。模型后端位于 `src/music_cover/backends`，模块契约位于 `src/music_cover/modules`。
- 增加输入/参数/代码/模型环境指纹、成功清单、运行锁、分阶段缓存和 attempt 记录。支持 `--stage`、`--from`、`--until`、`--plan`、`--status`；交付校验成功后更新发布链接。
- 自动移调改为默认 -6～+6 双向候选，使用音高分布匹配、参考质量与时间块稳定性；支持更长/多个歌声音区参考。推荐值与实际采用值分开，数据不足或参考未确认为歌声时保留原调并说明原因。
- 02 增加候选 CSV、离线 HTML 图表、谱/音频八度检查和移调后输入旋律 MIDI；10 增加生成移调遵循和换声保持检查，证据随评审包与 MIDI ZIP 交付。
- 新增[逐模块实操手册](docs/11_modular_walkthrough.md)及 `configs/tasks/qiu_yi_nong_bossa_nova_sun_yanzi.yaml`，使用孙燕姿参考、《秋意浓》及 Bossa Nova / Samba Jazz，输出到 `runs/lhd_test_modular`。

- 补充[模型权重指南](docs/12_model_weights.md)，集中说明 13 组模型的用途、文件位置、固定版本、下载、迁移和只读校验，并明确模型代码与权重的区别。

验证：45 项回归测试；两套孙燕姿《秋意浓》风格实验完成全部 12 阶段并通过交付检查。双向算法在真实《秋意浓》上采用 -2 半音；已知 -3/0/+3 半音的 F0 对照均通过。详细数值与听感限制见 [VALIDATION.md](VALIDATION.md)。

迁移：历史 v0.1 运行保持只读，不能直接续跑为模块化格式；请创建新的 `--run`。既有模块化运行的 02 算法升级会使相关缓存失效，后续依赖按需要重跑。媒体、歌词正文、模型、环境及 runs 不随 Git 上传；资源恢复见 [仓库说明](docs/08-repository.md)。

## v0.1 — 2026-10-23

增加最终 MP3、转换后成品分轨、各声部 MIDI、专业评审包及技术校验。代码提交 `83819b5`；保留完整串行 baseline、谱面移调及参考音色转换。

### 2026-10-28 · 杨坤SVC独立优化实验

- 保留原SVC与Seed-VC，新增opt-in杨坤优化profile和推理配置；在多曲目/编曲上比较固定Seed1000步模型。
- 加入隔离的数据清理、匹配编码器底模、F0、检索、增强、扩散和训练优化实验工具及资产锁。
- SVC标准接口增加严格匹配的vec256l9支持；ContentVec768/256均完成独立数值对照。
- 详细量化结果、未成功分支和限制见docs/19_svc_optimization.md；未收集主观盲听评分。
