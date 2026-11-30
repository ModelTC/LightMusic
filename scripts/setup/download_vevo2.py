#!/usr/bin/env python3
"""Install Vevo2 assets and scoped optional packages; never change base packages."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache/huggingface'))
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '180')


def main():
    from huggingface_hub import hf_hub_download
    from music_cover.audio import sha256
    from music_cover.vevo2 import assets, check_assets, RUNTIME
    lock = assets()
    for item in lock['assets']:
        p = ROOT / item['path']
        if p.is_file():
            if sha256(p) != item['sha256']:
                raise ValueError(f'Refusing to overwrite mismatched file: {p}')
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        print('Downloading', item['path'], flush=True)
        if 'repo_id' in item:
            downloaded = Path(hf_hub_download(item['repo_id'], item['filename'],
                revision=item['revision'], local_dir=ROOT / 'models/Vevo2'))
            if downloaded != p:
                raise ValueError('Unexpected download path')
        else:
            partial = p.with_suffix(p.suffix + '.part')
            urllib.request.urlretrieve(item['url'], partial)
            if sha256(partial) != item['sha256']:
                raise ValueError(f'Download checksum mismatch: {p}')
            partial.replace(p)
        if sha256(p) != item['sha256']:
            raise ValueError(f'Download checksum mismatch: {p}')
    runtime = ROOT / RUNTIME
    manifest = runtime / 'runtime_manifest.json'
    if not runtime.exists():
        temporary = runtime.with_name(runtime.name + '.installing')
        if temporary.exists():
            raise ValueError(f'Inspect incomplete dependency install: {temporary}')
        urls = [p['url'] + '#sha256=' + p['sha256'] for p in lock['runtime_packages']]
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-compile',
            '--target', str(temporary), *urls], check=True)
        records = {str(p.relative_to(temporary)): sha256(p) for p in temporary.rglob('*') if p.is_file()}
        (temporary / manifest.name).write_text(json.dumps({'packages': lock['runtime_packages'], 'files': records}, indent=2) + '\n')
        temporary.rename(runtime)
    from music_cover.backends.vevo2_compat import check_runtime
    check_runtime(ROOT)
    check_assets()
    print('Vevo2 assets and optional packages verified; existing environment unchanged')


if __name__ == '__main__':
    main()
