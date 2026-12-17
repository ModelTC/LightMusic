"""Convert a mixed song to a reference voice using LightMusic's YingMusic backend."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from music_cover.audio import decode
from music_cover.voice_mixing import mix_tracks


def run_backend(stage, source, work, *options):
    subprocess.run(
        [sys.executable, "-m", "music_cover.backends.cli", stage, "--device", "cuda",
         "--input", source, "--output", work, *options],
        cwd=work,
        check=True,
    )


def convert_song(input_audio, input_music, output_audio, *, keep_original_harmony=False, seed=42):
    reference = Path(input_audio).expanduser().resolve()
    music = Path(input_music).expanduser().resolve()
    output = Path(output_audio).expanduser().resolve()
    for source in (reference, music):
        if not source.is_file():
            raise FileNotFoundError(source)
    if output.suffix.lower() != ".mp3" or output in (reference, music):
        raise ValueError("Output must be an MP3 path distinct from both inputs")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".yingmusic-", dir=output.parent) as tmp:
        work = Path(tmp)
        ref = work / "reference.wav"
        info = decode(reference, ref, rate=44100, channels=1, duration=15)
        if info["duration_s"] < 1 or info["rms"] < 1e-5:
            raise ValueError("Reference must contain at least one second of audible vocals")

        song = work / "song.wav"
        decode(music, song)
        run_backend("separate", song, work)
        vocals = work / "vocals.wav"
        accompaniment = work / "instrumental.wav"
        if keep_original_harmony:
            run_backend("lead", vocals, work)
            vocals = work / "lead.wav"
            accompaniment = work / "mix_bed.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", work / "instrumental.wav",
                 "-i", work / "backing.wav", "-filter_complex", "amix=inputs=2:normalize=0",
                 "-c:a", "pcm_f32le", accompaniment],
                check=True,
            )

        mono = work / "vocals-mono.wav"
        decode(vocals, mono, rate=44100, channels=1)
        run_backend("convert_yingmusic", mono, work, "--reference", ref, "--steps", "100", "--seed", str(seed))
        mix = mix_tracks(song, vocals, accompaniment, work / "converted.wav", work)
        for warning in mix["warnings"]:
            print(warning, file=sys.stderr)
        return (work / "final.mp3").replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_audio", required=True, help="Reference voice (first 15 seconds)")
    parser.add_argument("--input_music", required=True, help="Original song")
    parser.add_argument("--output_audio", required=True, help="Destination MP3")
    parser.add_argument("--keep_original_harmony", nargs="?", const="true", default="false", choices=("true", "false"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        output = convert_song(
            args.input_audio, args.input_music, args.output_audio,
            keep_original_harmony=args.keep_original_harmony == "true", seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
