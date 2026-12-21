# 参与 LightMusic 开发

[English](CONTRIBUTING.md) · **简体中文** · [文档索引](docs/README_CN.md)

## 确定修改位置

| 需求 | 对应代码 |
|---|---|
| 命令参数、配置优先级、执行计划 | [pipeline.py](src/music_cover/pipeline.py) |
| 节点顺序、输入输出、缓存身份 | [modules](src/music_cover/modules/) 和 [engine.py](src/music_cover/engine.py) |
| 模型执行与环境选择 | [backends](src/music_cover/backends/) 和 [resources.py](src/music_cover/common/resources.py) |
| 单曲和批量声部选择 | [vocal_routing.py](src/music_cover/vocal_routing.py) 和 [batch_lm](batch_lm/) |

在后端进程内加载大型模型。修改节点时检查 `CODE` 依赖、参数默认值、产物角色、续跑行为和验证测试。保留音色包与产物的路径和摘要检查。英文文档要链接同名 `_CN.md` 中文版。修改流程时同步更新流程图。

## 提交前

在项目根目录用独立的 Python 3.11 环境执行。发布检查读取 Git 索引。只检查暂存变更时用 `--staged`。

```bash
python -m pip install -r configs/requirements-ci.txt
python scripts/check_project.py
python scripts/check_release.py --tracked
PYTHONPATH=src:tests python -m unittest test_release_checks test_yingmusic test_soulx test_vevo2
git diff --check
```

在[已部署的 CUDA 主机](docs/setup_CN.md)上准备好模型依赖、FFmpeg 和 Rubber Band 后执行全量测试。记录提交、命令及跳过的测试。影响音频时，在同一段素材上执行两种工作流并[校验产物](docs/operations_CN.md)。

```bash
source scripts/environment.sh
PYTHONPATH=.:src:tests envs/base/bin/python -m unittest discover -s tests -v
```

本地任务放在 `configs/local/`。提交时排除凭据、运行环境、媒体、权重、缓存、训练数据和运行目录。除非本次专门升级依赖，保留锁文件与子模块版本。用 `envs/base/bin/python scripts/setup/capture_environment.py --output-dir cache/environment_snapshot --skip-assets` 单独记录环境。
