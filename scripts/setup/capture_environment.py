#!/usr/bin/env python3
"""Record the environment actually used, without modifying shared packages."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from music_cover.common.macos import ENVIRONMENTS, OPTIONAL_ENVIRONMENTS, vendor_root


def output(args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='Defaults to cache/macos-optimized-snapshot on macOS and configs on Linux')
    parser.add_argument('--skip-assets', action='store_true', help='Skip full model-directory hashing')
    args = parser.parse_args()
    mac = platform.system() == 'Darwin'
    default_output = ROOT / ('cache/macos-optimized-snapshot' if mac else 'configs')
    args.output_dir = args.output_dir or default_output
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = "ffmpeg"
    if mac:
        os.environ.setdefault('UV_CACHE_DIR', str(ROOT / 'cache/uv'))
        # Match scripts/run_baseline.sh when the shell has another FFmpeg.
        search_path = os.environ.get('PATH', os.defpath)
        audio_tools = ROOT / 'envs/audio-tools/bin'
        if (audio_tools / 'ffmpeg').is_file() and (audio_tools / 'rubberband').is_file():
            search_path = str(audio_tools) + os.pathsep + search_path
        ffmpeg = shutil.which("ffmpeg", path=search_path)
        if ffmpeg is None:
            raise FileNotFoundError("ffmpeg was not found in the control environment or PATH")
    record = {"captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "ffmpeg": output([ffmpeg, "-version"]).splitlines()[0],
              "gpu": output(["system_profiler", "SPDisplaysDataType"]) if mac else output(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]),
              "environments": {}, "upstream": {}}
    if mac:
        record["ffmpeg_path"] = str(Path(ffmpeg).absolute())
    environments = (*ENVIRONMENTS, *OPTIONAL_ENVIRONMENTS) if mac else ("control", "sheetsage2", "separator", "base")
    for name in environments:
        target = ENVIRONMENTS.get(name, name) if mac else name
        python = str(ROOT / "envs" / target / "bin/python")
        if mac and not Path(python).is_file():
            continue
        code = """import sys,torch,numpy,importlib.metadata as m,json
packages = {}
for p in ['torchvision','torchaudio','transformers','huggingface-hub','safetensors','accelerate','soundfile','scipy','librosa','numba','onnxruntime','audio-separator','yue2-infer','triton','cuda-bindings','mido','pretty-midi','basic-pitch','demucs','speechbrain','faiss-cpu']:
    try: packages[p] = m.version(p)
    except m.PackageNotFoundError: pass
for distribution in m.distributions():
    if distribution.metadata['Name'].startswith('nvidia-'):
        packages.setdefault(distribution.metadata['Name'], distribution.version)
print(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':numpy.__version__,'packages':packages}))
"""
        versions = json.loads(output([python, "-c", code]))
        record["environments"][name] = versions
        freeze = output(["uv", "pip", "freeze", "--exclude-editable", "--python", python] if mac else
                        [python, "-m", "pip", "freeze", "--local"])
        if mac and name == 'yue2':
            freeze += "\n# YuE source: third_party/YuE (commit recorded in environments.lock.json)"
        (args.output_dir / f"{name}.installed.txt").write_text(freeze + "\n")
        if name == 'base':
            for backend in ['pitch', 'yue', 'seed-vc', 'rvc', 'svc', 'fish-diffusion']:
                (args.output_dir / f'{backend}-base.installed.txt').write_text(freeze + "\n")
    projects = ("YuE", "seed-vc", "YingMusic-SVC") if mac else ("YuE", "seed-vc", "so-vits-svc", "rvc")
    for name in projects:
        base = vendor_root(ROOT, "mps") if mac and name in {"YuE", "seed-vc", "YingMusic-SVC"} else ROOT
        directory = base / "third_party" / name
        if mac and not (directory / ".git").exists():
            continue
        record["upstream"][name] = output(["git", "rev-parse", "HEAD"], cwd=directory)
        if mac and name in {"YuE", "seed-vc", "YingMusic-SVC"}:
            from music_cover.common.io import identity
            from music_cover.common.resources import upstream_code
            backend = {"YuE": "yue", "seed-vc": "seed_vc", "YingMusic-SVC": "yingmusic_svc"}[name]
            record.setdefault("inference_source_sha256", {})[name] = identity(upstream_code(ROOT, backend, "mps"))
    (args.output_dir / "environments.lock.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    if args.skip_assets:
        print(f"Saved environment snapshot to {args.output_dir}; model hashes skipped")
        return
    # Compute hashes locally; distinguish them from the upstream download revision locks.
    assets = {}
    for path in sorted((ROOT / "models").rglob("*")):
        relative = path.relative_to(ROOT)
        if mac and relative == Path("models/separation/download_checks.json"):
            continue  # Historical diagnostics are not restored by the downloader.
        if not path.is_file() or any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT / "models").parts):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        assets[str(relative)] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    (args.output_dir / "local_assets.lock.json").write_text(json.dumps(assets, indent=2) + "\n")
    print(f"Saved environment and asset snapshots to {args.output_dir}")


if __name__ == "__main__":
    main()
