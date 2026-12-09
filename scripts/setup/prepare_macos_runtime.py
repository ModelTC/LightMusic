#!/usr/bin/env python3
"""Prepare private copies of the patched model repositories for MPS."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

from apply_macos_patches import PATCH_DIRECTORY, PATCHES, REVISIONS, ROOT, apply

sys.path.insert(0, str(ROOT / "src"))
from music_cover.common.macos import WORKSPACE


def prepare():
    projects = {name: revision for name, revision in REVISIONS.items()
                if (ROOT / "third_party" / name / ".git").exists()}
    lora = ROOT / "patches/seed-vc-lora-v1/implementation.patch"
    digest = hashlib.sha256(lora.read_bytes())
    for name, patch in PATCHES:
        if name in projects:
            digest.update(f"{name}/{projects[name]}/{patch}\n".encode())
            digest.update((PATCH_DIRECTORY / patch).read_bytes())
    for path in [Path(__file__), Path(__file__).with_name("apply_macos_patches.py")]:
        digest.update(path.read_bytes())
    destination = ROOT / "envs" / ("mps-optimized-" + digest.hexdigest()[:16])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mps-optimized-") as tmp:
        staging = Path(tmp) / "checkout"
        if not destination.exists():
            (staging / "third_party").mkdir(parents=True)
            for name, revision in projects.items():
                target = staging / "third_party" / name
                subprocess.run(["git", "clone", "--quiet", "--local", "--no-checkout",
                                str(ROOT / "third_party" / name), str(target)], check=True)
                subprocess.run(["git", "-C", str(target), "checkout", "--quiet", "--detach", revision],
                               check=True)
            apply(staging, projects)
            if "seed-vc" in projects:
                subprocess.run(["git", "-C", str(staging / "third_party/seed-vc"), "apply", str(lora)],
                               check=True)
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
        link = Path(tmp) / "optimized"
        link.symlink_to(destination.name)
        link.replace(ROOT / WORKSPACE)
    print(f"MPS model sources ready: {WORKSPACE}")


if __name__ == "__main__":
    prepare()
