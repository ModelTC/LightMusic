#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$(cd -- "$script_dir/../../.." && pwd)"

standalone=false
for arg in "$@"; do
  case "${arg%%=*}" in
    --input_audio|--input_music|--output_audio|--keep_original_harmony) standalone=true ;;
  esac
done
if [[ "$standalone" == true || "$*" == --help || "$*" == -h ]]; then
  export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  exec python "$script_dir/cover.py" "$@"
fi

source "$project/scripts/environment.sh"
run_voice_pipeline --stage 05_voice_conversion "$@" --voice-backend yingmusic_svc --voice-mode zero_shot
