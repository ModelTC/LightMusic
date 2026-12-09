#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ "${1:-}" == --help ]]; then
    echo 'Usage: bash scripts/setup/macos.sh [control|sheetsage2|yue2|separator|seed-vc|review|voice-metrics|yingmusic ...]'
    echo 'Default: generation, separation, Seed-VC and review. Add yingmusic for YingMusic-SVC.'
    exit 0
fi
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Requires Apple Silicon macOS' >&2; exit 1; }
command -v uv >/dev/null
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/cache/python}"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HOME="$ROOT/cache/huggingface"
mkdir -p envs cache
if [[ $# == 0 ]]; then
    set -- sheetsage2 yue2 separator seed-vc review voice-metrics
fi
for name in control "$@"; do
    case "$name" in
        control|sheetsage2) target="$name"; base="$name" ;;
        yue2|separator|seed-vc) target="$name-torch215"; base="$target" ;;
        yingmusic) target=seed-vc-torch215; base="$target" ;;
        voice-metrics) target="$name"; base=seed-vc-torch215 ;;
        review) target=review; base=separator-torch215 ;;
        *) echo "Unknown environment: $name" >&2; exit 2 ;;
    esac
    if [[ ! -x "envs/$target/bin/python" ]]; then
        uv venv --python 3.11 "envs/$target"
    fi
    interpreter="envs/$target/bin/python"
    uv pip sync --require-hashes --python "$interpreter" "configs/macos/$base.txt"
    if [[ -f "configs/macos/$name-extra.txt" ]]; then
        uv pip install --no-deps --python "$interpreter" -r "configs/macos/$name-extra.txt"
    fi
    case "$name" in
        yue2)
            git submodule update --init -- third_party/YuE ;;
        seed-vc|voice-metrics)
            git submodule update --init -- third_party/seed-vc ;;
        yingmusic) git submodule update --init -- third_party/YingMusic-SVC ;;
    esac
done
envs/control/bin/python scripts/setup/prepare_macos_runtime.py
