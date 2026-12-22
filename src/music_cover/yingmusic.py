"""Pinned, local-only YingMusic-SVC assets and inference inputs."""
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
    if mode not in {'zero_shot', 'lora'} or bool(profile) != (mode == 'lora'):
        raise ValueError('YingMusic-SVC expects zero_shot without a profile or lora with adapter.pt or model.pt')
    root = Path(root)
    files = {'checkpoint': root / CHECKPOINT, 'config': root / CONFIG}
    if profile:
        files['profile'] = (root / Path(profile).expanduser()).resolve()
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {'backend': 'yingmusic_svc', 'mode': mode, **files}


def _audio_info(path, role):
    info = inspect_audio(path)
    if info['sample_rate'] != 44100 or info['channels'] != 1:
        raise ValueError(f'YingMusic-SVC {role} must be 44.1 kHz mono')
    if info['duration_s'] < 1 or info['rms'] < 1e-5:
        raise ValueError(f'YingMusic-SVC {role} must contain audible audio')
    return info


def validate_reference(reference):
    ref_info = _audio_info(reference, 'reference')
    if ref_info['frames'] > 25 * 44100:
        raise ValueError('YingMusic-SVC reference exceeds 25 seconds; select an explicit window in stage 00')
    return ref_info


def validate_audio(source, reference):
    return _audio_info(source, 'source'), validate_reference(reference)


def validate_output(source_info, converted):
    info = inspect_audio(converted)
    if info['sample_rate'] != 44100 or info['channels'] != 1 or info['rms'] < 1e-5:
        raise ValueError('Invalid YingMusic-SVC output format or silent output')
    # Native mel/vocoder framing can lose at most one hop. Do not let stage 06
    # padding hide a dropped chunk or a truncated song tail.
    if abs(info['frames'] - source_info['frames']) > 2 * 512:
        raise ValueError('YingMusic-SVC output duration mismatch before mixing')
    return info
