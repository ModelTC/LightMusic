"""Shared stem selection, pitch processing and mixing for both cover entry points."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
import soundfile as sf

ROLES = {'joint': ('total',), 'separate': ('lead', 'backing'),
         'lead': ('lead',), 'backing': ('backing',)}


def resolve_route(vocal_mode='both', both_strategy='joint'):
    if vocal_mode not in ('both', 'lead', 'backing'):
        raise ValueError('vocal_mode must be both, lead or backing')
    if both_strategy not in ('joint', 'separate'):
        raise ValueError('both_strategy must be joint or separate')
    return both_strategy if vocal_mode == 'both' else vocal_mode


def route_for(request):
    # Requests serialized before routing was introduced always replaced the lead.
    route = resolve_route(request.get('vocal_mode', 'lead'), request.get('both_strategy', 'joint'))
    if 'backing' not in ROLES[route] and (request.get('backing_voice_profile') or request.get('backing_reference')):
        raise ValueError('A second voice requires --vocal-mode both --both-strategy separate or --vocal-mode backing')
    return route


def transpose_track(source, target, semitones, primary):
    """Shift once, leaving headroom for Rubber Band CLI and retaining the source timeline."""
    from .modules.vocal_separation import shift
    source, target = Path(source), Path(target)
    if not semitones:
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        return target
    info = sf.info(source)
    with TemporaryDirectory(dir=target.parent) as temp:
        prepared = source
        scale = 1.
        if primary:
            x = sf.read(source, dtype='float32')[0]
            if np.max(np.abs(x)) > .49:
                scale = float(max(2., np.max(np.abs(x)) * 2))
                prepared = Path(temp) / 'headroom.wav'
                sf.write(prepared, x / scale, info.samplerate, subtype='FLOAT')
        shift(prepared, target, semitones, primary)
    y, sr = sf.read(target, dtype='float32', always_2d=True)
    if (sr != info.samplerate or y.shape[1] != info.channels or
            abs(len(y) - info.frames) > .1 * sr or not np.isfinite(y).all()):
        raise ValueError(f'Invalid transposition output for {source.name}')
    if primary:
        scale = min(scale, .999 / max(float(np.max(np.abs(y))), 1e-9))
    if scale != 1 or len(y) != info.frames:
        from .audio import fit_length
        sf.write(target, fit_length(y, info.frames) * scale, sr, subtype='FLOAT')
    return target


def mix_routed(cover, sources, converted, output, *, mp3_bitrate_kbps=320):
    """Only add untouched vocals when they were not replaced."""
    from .voice_mixing import mix_stems
    for route, roles in ROLES.items():
        if set(roles) == set(converted):
            break
    else:
        raise ValueError(f'Invalid converted stems: {list(converted)}')
    expected = {'instrumental', 'total'} if route == 'joint' else {'instrumental', 'lead', 'backing'}
    if set(sources) != expected:
        raise ValueError(f'Expected {sorted(expected)} for {route}')
    return mix_stems(cover, sources, converted, output, route=route, roles=roles,
                     mp3_bitrate_kbps=mp3_bitrate_kbps)
