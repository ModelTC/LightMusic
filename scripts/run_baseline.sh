#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "${PROJECT_ROOT}/scripts/environment.sh"
if [[ "$(uname -s)" == Darwin ]]; then
    export PYTHONPATH="${PROJECT_ROOT}/envs/mps-optimized/third_party/YuE/src:${PYTHONPATH}"
    export PYTORCH_ENABLE_MPS_FALLBACK=0
fi
exec "${PROJECT_ROOT}/envs/control/bin/python" -m music_cover.pipeline "$@"
