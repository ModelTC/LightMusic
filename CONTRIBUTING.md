# 代码维护与 GitHub 提交准备

先查看已有改动，不要 reset 掉未提交的部署与 LoRA 实现。新实验配置放 `configs/local/`，公开模板放 `configs/examples/`。环境、缓存、模型、数据和 runs 不进入源码提交。

## 开发前

```bash
git status --short
git diff --stat
git submodule status
source scripts/environment.sh
envs/base/bin/python scripts/setup/apply_seed_vc_lora.py --check
```

LoRA 原生实现通过 [补丁 manifest](patches/seed-vc-lora-v1/manifest.json) 固定到 Seed-VC 上游 commit。首次部署执行 `python3 scripts/setup/apply_seed_vc_lora.py`；安装器拒绝覆盖不匹配的本地修改。改原生 LoRA 时同步补丁、哈希和测试，不能只留下子模块 dirty 标记。

## 源码与 CPU 回归

已部署服务器：

```bash
envs/base/bin/python scripts/check_project.py --output cache/source_check.json
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src envs/base/bin/python -m unittest discover -s tests -v
```

无 GPU/模型的轻量 CI 使用 Python 3.11：

```bash
python -m pip install -r configs/requirements-ci.txt
python scripts/check_project.py
PYTHONPATH=src python -m unittest discover -s tests -p 'test_lora*.py' -v
python -m unittest discover -s tests -p 'test_yingmusic.py' -v
python -m unittest discover -s tests -p 'test_soulx.py' -v
python -m unittest discover -s tests -p 'test_vevo2.py' -v
python -m unittest discover -s tests -p 'test_release_checks.py' -v
```

[source-checks.yml](.github/workflows/source-checks.yml) 在 push/PR 执行上述检查与全索引发布检查。它不训练、不下载模型，不代表歌曲听感验收。原生小型 CPU LoRA 测试需要 Torch，位于 `tests/test_native_seed_vc_lora.py`，随服务器全量测试运行。

回归覆盖空变量、validation/test 顺序、checkpoint/报告哈希、失败 attempt 隔离、窗口越界和只读配置预览。模型行为改动还需在授权的真实任务上验证 05→06、解码及模型/产物哈希。不要为通过测试修改历史数据划分和证据。

## 接入文件必须成组审阅

新增后端的来源与实现要能从一次提交中恢复。当前 YingMusic、SoulX 和 Vevo2 应包括：

| 范围 | 文件 |
|---|---|
| 固定上游 | `.gitmodules` 与三个 `third_party/` gitlink |
| 资产及准备入口 | 对应 `configs/*_assets.lock.json`、`scripts/setup/download_*.py` |
| 运行与兼容 | `src/music_cover/backends/` 适配器及兼容层、轻量资产模块 |
| 公共路由 | `voice.py`、`modules/voice_conversion.py`、`backends/cli.py`、`pipeline.py`、`common/resources.py` |
| 用户入口 | `scripts/05_voice_conversion/<backend>/run.sh`、公开配置模板 |
| 回归与说明 | 对应测试/fixture、CI、英文与中文 README、USAGE、模型指南、skill、VALIDATION、CHANGELOG |

Vevo2 的专用安装目录、模型、音频与 runs 不属于源码。Seed-VC 子模块本地 LoRA 改动由主仓库补丁复现，不将 dirty 状态冒充新上游 commit。`scripts/environment.sh` 的已有项目内音频工具支持也是候选源码，审阅时保留其实际用途。

文档要区分当前接口与历史实验；表格使用实际 CLI 后端名，写清固定步数、模式、原生采样率和参考政策。示例放 `configs/examples/`，使用用户可替换的项目相对路径。当前 GitHub CI 不执行 GPU 推理；335 项 CPU 回归及各模型整曲实测的日期和范围记录在 [VALIDATION](VALIDATION.md)。

## 提交前

逐项审阅后暂存本次准备提交的源码：

```bash
git diff --check
git diff --stat
# git add <已审阅的文件>
git diff --cached --stat
envs/base/bin/python scripts/check_release.py --staged --output cache/release_check.json
```

`--staged` 检查实际暂存字节，`--tracked` 检查整个索引。未暂存修改和未跟踪新文件都不会自动纳入检查。准备阶段可复制真实索引到独立临时文件，通过 `GIT_INDEX_FILE` 仅添加明确选中的候选源码，再运行这两项检查；保存候选文件清单及 SHA256，并确认真实索引字节未变。这是候选预检，不等于已暂存或已提交。

正式提交时逐项审阅并暂存，再对真实索引重跑检查。不使用 `git add .` 把未审阅的实验配置混入候选集合。检查器不会自动提交或推送。

检查器拒绝运行产物、模型/媒体、私有配置、执行配置中的机器路径、常见密钥文件与超大文件；它不是完整秘密扫描器，仍需审阅 diff。子模块只记录固定 gitlink。

以下现有文件保留：

- `configs/*.installed.txt` 是历史环境取证与运行身份，可能含本地 wheel 来源。检查器明确列为 warning；它们不是可移植安装清单，不能直接 pip install。本次保留字节，避免使已完成的 00–04 缓存身份失效。以后从发布中去掉历史路径时，需要同步迁移运行身份策略。
- `configs/seed_svc.local.yml` 已跟踪且使用项目相对模型路径，是运行配置；其他新本地配置放 `configs/local/`。
- 历史实验文档可保留，但素材不随 Git 提供；新使用入口不要依赖某台服务器或旧 run。

后续迭代先在 CHANGELOG 中记录未发布变化；准备新版本时同步 VERSION、README、skill 和验证范围。本版源码位于 main 分支；创建 tag 或 GitHub Release 是另一个显式发布动作。
