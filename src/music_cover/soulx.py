"""Pinned SoulX-Singer-SVC assets and native audio contracts; no Torch import."""
import json
import math
from pathlib import Path
from .audio import sha256, inspect_audio
from .common.paths import ROOT

LOCK = 'configs/soulx_singer_svc_assets.lock.json'
OFFICIAL_STEPS = 32
SAMPLE_RATE = 24000
HOP = 480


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
            raise ValueError(f'SoulX-Singer-SVC asset checksum mismatch: {path}')
    return lock


def resolve_voice(mode, profile, root=ROOT):
    if mode != 'zero_shot' or profile:
        raise ValueError('soulx_singer_svc supports zero_shot without a voice_profile')
    root = Path(root)
    result = {'backend': 'soulx_singer_svc', 'mode': 'zero_shot',
              'checkpoint': root / 'models/SoulX-Singer/model-svc.pt',
              'config': root / 'third_party/SoulX-Singer/soulxsinger/config/soulxsinger.yaml'}
    for name in ('checkpoint', 'config'):
        if not result[name].is_file(): raise FileNotFoundError(result[name])
    return result


def validate_audio(source, reference):
    records = [inspect_audio(p) for p in (source, reference)]
    for role, info in zip(('source', 'reference'), records):
        if info['channels'] != 1 or info['sample_rate'] != SAMPLE_RATE:
            raise ValueError(f'SoulX {role} must be 24 kHz mono')
        if info['duration_s'] < 1 or info['rms'] < 1e-5:
            raise ValueError(f'SoulX {role} must contain audible audio')
    if records[1]['frames'] > 25 * SAMPLE_RATE:
        raise ValueError('SoulX reference exceeds 25 seconds; select a window in stage 00')
    return records


def f0_frames(samples):
    return math.ceil(samples / HOP)


def bound_segments(overlaps, segments, max_seconds=30, frame_rate=50):
    """Bound Whisper context without removing any official selected write frames.

    Upstream may merge a short interval with the following 30-second interval,
    exceeding its declared maximum. Split only those write intervals evenly on
    the F0 grid and retain as much preceding context as the 30s limit allows.
    """
    if len(overlaps) != len(segments):
        raise ValueError('SoulX segment lists differ in length')
    limit = round(max_seconds * frame_rate)
    bounded_overlaps, bounded_segments, changes = [], [], []
    for index, ((a, b), (start, end)) in enumerate(zip(overlaps, segments)):
        a, b, start, end = [round(v * frame_rate) for v in (a, b, start, end)]
        if not (0 <= a <= start < end == b):
            raise ValueError('Invalid SoulX overlap/write interval')
        pieces = math.ceil((end - start) / limit)
        cuts = [start + (end - start) * i // pieces for i in range(pieces + 1)]
        for left, right in zip(cuts, cuts[1:]):
            context_start = max(a, right - limit)
            bounded_overlaps.append((context_start / frame_rate, right / frame_rate))
            bounded_segments.append((left / frame_rate, right / frame_rate))
        if b - a > limit:
            changes.append({'official_index': index, 'official_input_frames': b - a,
                            'pieces': pieces, 'frame_rate': frame_rate})
    return bounded_overlaps, bounded_segments, changes


def validate_f0(f0, samples, *, reference=False):
    import numpy as np
    if f0.ndim != 1 or not np.isfinite(f0).all() or np.any(f0 < 0):
        raise ValueError('Invalid SoulX F0 values or dimensions')
    if len(f0) != f0_frames(samples):
        raise ValueError('SoulX F0 does not cover the complete audio timeline')
    if np.count_nonzero(f0 > 0) < 10:
        raise ValueError('SoulX reference/source has insufficient voiced F0')
    return {'frames': len(f0), 'hop_seconds': HOP / SAMPLE_RATE,
            'voiced_frames': int(np.count_nonzero(f0 > 0)), 'reference': reference}


def validate_output(source_info, path):
    info = inspect_audio(path)
    if info['sample_rate'] != SAMPLE_RATE or info['channels'] != 1 or info['rms'] < 1e-5:
        raise ValueError('Invalid or silent SoulX output')
    if info['frames'] != source_info['frames']:
        raise ValueError('SoulX output duration differs from its native input')
    return info
