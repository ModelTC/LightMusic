#!/usr/bin/env python3
"""Download pinned SoulX-Singer inference assets into the existing project layout."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache/huggingface'))
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '180')


def main():
    from huggingface_hub import hf_hub_download
    from music_cover.audio import sha256
    from music_cover.soulx import assets, check_assets
    for item in assets(ROOT)['assets']:
        target = ROOT / item['path']
        if target.is_file():
            if target.stat().st_size != item['bytes'] or sha256(target) != item['sha256']:
                raise ValueError(f'Existing model checksum mismatch; refusing to overwrite: {target}')
            continue
        hf_hub_download(item['repo_id'], item['filename'], revision=item['revision'], local_dir=target.parent)
    check_assets(ROOT)
    print('SoulX-Singer-SVC source and model checksums verified')


if __name__ == '__main__':
    main()
