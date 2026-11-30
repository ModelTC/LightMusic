# 当前架构

控制器 `src/music_cover/pipeline.py` 解析任务，`engine.py` 管理依赖、缓存、锁和交付。`modules/` 声明输入、输出和参数，`backends/` 在独立 Python 进程中执行模型。当前 05 支持七种后端、九条路线，接口矩阵见 [README](../README_CN.md)。

```mermaid
flowchart TD
  A[00 原曲 / 歌词 / 参考人声] --> B[01 SheetSage2 转谱]
  A --> C[02 音区分析与选调]
  B --> C
  C -->|generated| D[03 YuE2 新编曲]
  C -->|original| E[04 主唱 / 伴唱 / 乐器分离与移调]
  D --> E
  E --> F[05 所选后端只转换主唱]
  E -->|保留伴唱与乐器| G[06 对齐与混音]
  F --> G
  G --> H[07 评审分轨]
  G --> I[08 成品转谱]
  H --> J[09 分轨 MIDI]
  I --> J
  G --> K[10 技术评估]
  J --> K
  K --> L[11 核验并生成本地交付包]
```

`original` 跳过 03；`--no-review` 跳过 07–09，保留 10–11。`transpose=0` 保留原调；其他设置由 02 决定移调，04 对原编曲分轨执行一致的半音变化。05 不额外自动移调。11 的“交付”是本地文件打包，不表示上传到外部服务。

## 主唱与音色路由

04 先分离总人声与乐器，再平均 anvuew 和 Frazer Karaoke BS-RoFormer 的主唱估计；伴唱为总人声减去主唱。04 的 `vocals` 输出角色指向实际用于换声的主唱，不能把一级分离的 `vocals.wav` 文件名误当作该角色。

| 路线 | 05 条件与实现 | 原生 converted.wav |
|---|---|---|
| Seed-VC V1 | 参考零样本、全量微调档案或 LoRA 档案 | 44.1 kHz 单声道 |
| YingMusic-SVC | 任务参考，官方 100 步 | 44.1 kHz 单声道 |
| SoulX-Singer-SVC | 任务参考，官方 SVC 模型，32 步 / CFG 3 | 24 kHz 单声道 |
| Vevo2 FM-only | 任务参考，内容/风格 tokenizer + FM + Vocos，32 步 | 24 kHz 单声道 |
| so-vits-svc / RVC / Fish Diffusion | 已训练并导出的歌手模型；RVC 另需索引 | 由适配器输出供 06 使用 |

参考条件零样本路线不启动训练。人物训练位于各后端独立 training 入口，产出版本化 `voice.json`；主流程只消费已导出的模型。单曲伪标签微调不是当前支持路线。

## 实现与环境边界

| 层 | 职责 | 位置 |
|---|---|---|
| 入口 | 任务解析、预检、阶段选择、后端配置 | `pipeline.py`、`scripts/*/run.sh` |
| 编排 | 依赖、attempt、缓存哈希、本地交付 | `engine.py` |
| 阶段 | 输入角色、参数与输出角色 | `modules/` |
| 音色解析 | 后端与模式、模型/参考身份 | `voice.py`、`yingmusic.py`、`soulx.py`、`vevo2.py` 及人物模型模块 |
| 模型执行 | 重型库与上游命名空间隔离 | `backends/` |
| 资源身份 | 后端解释器、资产锁、预检与缓存依赖 | `common/resources.py` |
| 验收 | ECAPA/F0、候选技术门槛、交付完整性 | `voice_candidates.py`、`backends/voice_metrics.py`、`common/validation.py` |

所有 05 后端使用现有 `envs/base/bin/python`。控制器使用 `envs/control`，01/08 使用 `envs/sheetsage2`，评审组件使用 `envs/separator`。具体执行以 `command.json` 为准，见 [环境说明](03-environment.md)。

SoulX 的 Transformers 兼容层与 Vevo2 的可选依赖/导入补丁只在各自进程生效。固定子模块源码、资产锁、兼容实现及运行参数共同构成可复查身份。更改资产只纳入对应后端的资源签名；公共实现或阶段契约变化仍可能使相关缓存失效。

## 复用与验收

切换后端会清除旧后端的私有配置和档案；对照实验通过 fork 引用经过哈希验证的 00–04，并保留源 run。fork 保留原参考，换目标参考需从新 00 建立任务。

生成状态与质量评价分开：文件生成成功不等于听感合格。无合格微调候选时仍可保留默认试听输出，推荐字段可能为空。使用 [当前操作说明](../USAGE.md)、[指标定义](05-evaluation.md) 与 [验收记录](../VALIDATION.md) 判断实际状态。初始设计保存在 [历史架构](archive/01-architecture_before_cleanup_20261029.md)。
