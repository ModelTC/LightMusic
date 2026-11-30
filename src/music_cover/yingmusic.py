"""Pinned, local-only YingMusic-SVC assets and zero-shot input contracts."""
import json
from pathlib import Path
from .audio import sha256, inspect_audio
from .common.paths import ROOT

LOCK = 'configs/yingmusic_svc_assets.lock.json'
CHECKPOINT = 'models/YingMusic-SVC/YingMusic-SVC-full.pt'
CONFIG = 'third_party/YingMusic-SVC/configs/YingMusic-SVC.yml'
OFFICIAL_STEPS = 100


def assets(root=ROOT):
    return json.loads((Path(root) / LOCK).read_text())


def check_assets(root=ROOT):
    root = Path(root)
    lock = assets(root)
    for item in lock['assets'] + lock['source']['files']:
        path = root / item['path']
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError(f'YingMusic-SVC asset checksum mismatch: {path}')
    return lock


def resolve_voice(mode, profile, root=ROOT):
    if mode != 'zero_shot' or profile:
        raise ValueError('yingmusic_svc supports zero_shot without a voice_profile')
    result = {'backend': 'yingmusic_svc', 'mode': 'zero_shot',
              'checkpoint': Path(root) / CHECKPOINT, 'config': Path(root) / CONFIG}
    for key in ('checkpoint', 'config'):
        if not result[key].is_file():
            raise FileNotFoundError(result[key])
    return result


def validate_audio(source, reference):
    source_info, ref_info = inspect_audio(source), inspect_audio(reference)
    for role, info in [('source', source_info), ('reference', ref_info)]:
        if info['sample_rate'] != 44100 or info['channels'] != 1:
            raise ValueError(f'YingMusic-SVC {role} must be 44.1 kHz mono')
        if info['duration_s'] < 1 or info['rms'] < 1e-5:
            raise ValueError(f'YingMusic-SVC {role} must contain audible audio')
    if ref_info['frames'] > 25 * 44100:
        raise ValueError('YingMusic-SVC reference exceeds 25 seconds; select an explicit window in stage 00')
    return source_info, ref_info


def validate_output(source_info, converted):
    info = inspect_audio(converted)
    if info['sample_rate'] != 44100 or info['channels'] != 1 or info['rms'] < 1e-5:
        raise ValueError('Invalid YingMusic-SVC output format or silent output')
    # Native mel/vocoder framing can lose at most one hop. Do not let stage 06
    # padding hide a dropped chunk or a truncated song tail.
    if abs(info['frames'] - source_info['frames']) > 2 * 512:
        raise ValueError('YingMusic-SVC output duration mismatch before mixing')
    return info
