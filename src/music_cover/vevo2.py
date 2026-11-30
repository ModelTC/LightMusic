"""Vevo2 FM-only assets and exact, bounded audio timeline contracts."""
import json
import math
from pathlib import Path
from .audio import inspect_audio, sha256
from .common.paths import ROOT

LOCK = 'configs/vevo2_assets.lock.json'
OFFICIAL_STEPS = 32
SAMPLE_RATE = 24000
HOP = 480
TOKEN_HOP = 1920
RUNTIME = 'third_party/vevo2_runtime'
CHECKPOINT = 'models/Vevo2/acoustic_modeling/fm_emilia101k_singnet7k_repa/model.safetensors'
CONFIG = 'models/Vevo2/acoustic_modeling/fm_emilia101k_singnet7k_repa/config.json'


def assets(root=ROOT):
    return json.loads((Path(root) / LOCK).read_text())


def check_assets(root=ROOT):
    root = Path(root)
    lock = assets(root)
    for item in lock['assets'] + lock['source']['files']:
        p = root / item['path']
        if not p.is_file():
            raise FileNotFoundError(p)
        if (item.get('bytes') is not None and p.stat().st_size != item['bytes']) or sha256(p) != item['sha256']:
            raise ValueError(f'Vevo2 asset checksum mismatch: {p}')
    return lock


def resolve_voice(mode, profile, root=ROOT):
    if mode != 'zero_shot' or profile:
        raise ValueError('vevo2 supports zero_shot without a voice_profile')
    result = {'backend': 'vevo2', 'mode': 'zero_shot',
              'checkpoint': Path(root) / CHECKPOINT, 'config': Path(root) / CONFIG}
    for role in ('checkpoint', 'config'):
        if not result[role].is_file():
            raise FileNotFoundError(result[role])
    return result


def validate_audio(source, reference):
    result = [inspect_audio(p) for p in (source, reference)]
    for role, item in zip(('source', 'reference'), result):
        if item['sample_rate'] != SAMPLE_RATE or item['channels'] != 1:
            raise ValueError(f'Vevo2 {role} must be 24 kHz mono')
        if item['duration_s'] < 1 or item['rms'] < 1e-5:
            raise ValueError(f'Vevo2 {role} needs at least one second of audible audio')
    if result[1]['frames'] > 25 * SAMPLE_RATE:
        raise ValueError('Vevo2 reference exceeds 25 seconds; select a stage-00 window')
    return result


def chunk_plan(samples, max_seconds=24, overlap_seconds=.64):
    """Balanced token-grid windows; source and reference are encoded separately.

    The official Whisper encoder accepts at most 30 seconds. Padding on the
    80-ms token grid also avoids prompt/token length rounding changing duration.
    Only the last <80 ms is padding; no source samples are omitted.
    """
    if samples < SAMPLE_RATE:
        raise ValueError('Source is shorter than one second')
    if not 1 <= max_seconds <= 30 or not 0 < overlap_seconds < max_seconds:
        raise ValueError('Invalid Vevo2 window limits')
    total = math.ceil(samples / TOKEN_HOP)
    width = math.floor(max_seconds * SAMPLE_RATE / TOKEN_HOP)
    overlap = math.ceil(overlap_seconds * SAMPLE_RATE / TOKEN_HOP)
    if width <= overlap:
        raise ValueError('Overlap exceeds the token window')
    if total <= width:
        return [(0, total * TOKEN_HOP)]
    count = math.ceil((total - overlap) / (width - overlap))
    starts = [(total - width) * i // (count - 1) for i in range(count)]
    return [(a * TOKEN_HOP, (a + width) * TOKEN_HOP) for a in starts]


def overlap_weights(plan, index):
    import numpy as np
    start, end = plan[index]
    weights = np.ones(end - start, dtype=np.float64)
    if index:
        n = plan[index - 1][1] - start
        if n <= 0:
            raise ValueError('Vevo2 windows do not overlap')
        weights[:n] = np.sin((np.arange(n) + .5) / n * np.pi / 2) ** 2
    if index + 1 < len(plan):
        n = end - plan[index + 1][0]
        if n <= 0:
            raise ValueError('Vevo2 windows do not overlap')
        weights[-n:] *= np.cos((np.arange(n) + .5) / n * np.pi / 2) ** 2
    return weights


def validate_output(source, path):
    result = inspect_audio(path)
    if result['sample_rate'] != SAMPLE_RATE or result['channels'] != 1 or result['rms'] < 1e-5:
        raise ValueError('Invalid or silent Vevo2 output')
    if result['frames'] != source['frames']:
        raise ValueError('Vevo2 output does not cover the exact source timeline')
    return result
