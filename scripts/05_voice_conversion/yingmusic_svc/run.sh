#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Keep the existing stage-05 command for pipeline runs.
standalone=false
for arg in "$@"; do
  case "$arg" in
    --input_audio|--input_audio=*|--input_music|--input_music=*|--output_audio|--output_audio=*)
      standalone=true; break ;;
  esac
done
if [[ "$standalone" == false && "$*" != --help && "$*" != -h ]]; then
  source "$project/scripts/environment.sh"
  run_voice_pipeline --stage 05_voice_conversion "$@" --voice-backend yingmusic_svc --voice-mode zero_shot
fi

export PYTHONPATH="$project/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec python - "$@" <<'PY'
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser(prog="run.sh", description="Convert the vocals of a mixed song using a reference voice.")
parser.add_argument("--input_audio", required=True, type=Path, help="Reference voice (first 15 seconds)")
parser.add_argument("--input_music", required=True, type=Path, help="Original song")
parser.add_argument("--output_audio", required=True, type=Path, help="Destination MP3")
parser.add_argument("--keep_original_harmony", nargs="?", const="true", default="false", choices=("true", "false"))
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
reference, music, output = (p.expanduser().resolve() for p in (args.input_audio, args.input_music, args.output_audio))
if not reference.is_file() or not music.is_file():
    parser.error("Both input audio files must exist")
if output.suffix.lower() != ".mp3" or output in (reference, music):
    parser.error("--output_audio must be an MP3 path distinct from both inputs")

from music_cover.audio import decode
from music_cover.voice_mixing import mix_tracks

output.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=".yingmusic-", dir=output.parent) as tmp:
    work = Path(tmp)

    def backend(stage, source, *extra):
        subprocess.run([sys.executable, "-m", "music_cover.backends.cli", stage, "--device", "cuda",
                        "--input", source, "--output", work, *extra], cwd=work, check=True)

    ref, song = work / "reference.wav", work / "song.wav"
    info = decode(reference, ref, rate=44100, channels=1, duration=15)
    if info["duration_s"] < 1 or info["rms"] < 1e-5:
        parser.error("Reference must contain at least one second of audible vocals")
    decode(music, song)
    backend("separate", song)
    vocals, bed = work / "vocals.wav", work / "instrumental.wav"
    if args.keep_original_harmony == "true":
        backend("lead", vocals)
        bed = work / "mix_bed.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", work / "instrumental.wav",
                        "-i", work / "backing.wav", "-filter_complex", "amix=inputs=2:normalize=0",
                        "-c:a", "pcm_f32le", bed], check=True)
        vocals = work / "lead.wav"
    mono = work / "vocals-mono.wav"
    decode(vocals, mono, rate=44100, channels=1)
    backend("convert_yingmusic", mono, "--reference", ref, "--steps", "100", "--seed", str(args.seed))
    mix = mix_tracks(song, vocals, bed, work / "converted.wav", work)
    for warning in mix["warnings"]:
        print(warning, file=sys.stderr)
    (work / "final.mp3").replace(output)
print(output)
PY
