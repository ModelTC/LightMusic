# Contributing to LightMusic

**English** · [简体中文](CONTRIBUTING_CN.md) · [Guides](docs/README.md)

## Find the change boundary

| Area | Start here |
|---|---|
| Task flags, config precedence and plans | [pipeline.py](src/music_cover/pipeline.py) |
| Stage order, inputs, outputs and cache identity | [modules](src/music_cover/modules/) and [engine.py](src/music_cover/engine.py) |
| Model execution and runtime selection | [backends](src/music_cover/backends/) and [resources.py](src/music_cover/common/resources.py) |
| Single-song and folder routing | [vocal_routing.py](src/music_cover/vocal_routing.py) and [batch_lm](batch_lm/) |

Keep heavy model imports inside the backend process. When changing a stage, check its `CODE` dependencies, parameter defaults, artifact roles, resume behavior and validation tests. Keep path and checksum checks for profiles and generated files. Add English documentation and link to a matching `_CN.md` file. Update the diagrams when routing changes.

## Before submitting

Run from the project root in a clean Python 3.11 environment. The release check examines the Git index. Use `--staged` to inspect only staged changes.

```bash
python -m pip install -r configs/requirements-ci.txt
python scripts/check_project.py
python scripts/check_release.py --tracked
PYTHONPATH=src:tests python -m unittest test_release_checks test_yingmusic test_soulx test_vevo2
git diff --check
```

On a [deployed CUDA host](docs/setup.md), run the full suite with the model dependencies, FFmpeg and Rubber Band available. Record the commit, commands and any skipped tests. For changes affecting audio, run both workflows on the same excerpt and [verify the outputs](docs/operations.md).

```bash
source scripts/environment.sh
PYTHONPATH=.:src:tests envs/base/bin/python -m unittest discover -s tests -v
```

Keep local tasks in `configs/local/`. Exclude credentials, runtimes, media, weights, caches, training data and run directories from commits. Preserve lock files and submodule revisions unless updating them deliberately. Capture a separate environment report with `envs/base/bin/python scripts/setup/capture_environment.py --output-dir cache/environment_snapshot --skip-assets`.
