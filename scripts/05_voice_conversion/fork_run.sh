#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${PROJECT_ROOT}/scripts/environment.sh"
python="${MUSIC_COVER_BASE_PREFIX}/bin/python"
if [[ "$(uname -s)" == Darwin ]]; then
    python="${PROJECT_ROOT}/envs/control/bin/python"
fi
exec "$python" "${PROJECT_ROOT}/scripts/fork_voice_run.py" "$@"
