#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${PROJECT_ROOT}/scripts/environment.sh"
run_voice_pipeline --stage 05_voice_conversion --voice-mode zero_shot "$@" --voice-backend yingmusic_svc
