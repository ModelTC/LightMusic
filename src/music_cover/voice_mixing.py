"""Voice result mixing with advisory quality checks and explicit timing policy."""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from .audio import read_at, fit_length, shift_audio, export_limited, export_mp3, envelope
from .voice_alignment import assess_alignment

RATE = 48000


def _follow_backing(source, replacement):
    """Match sparse harmonies with a smooth, bounded gain. Never introduce dry vocals."""
    hop = RATE // 100
    def smoothed(x):
        return np.sqrt(gaussian_filter1d(envelope(x, hop) ** 2, 6))
    if len(source) < hop:
        return np.zeros_like(replacement), 0.
    s, t = smoothed(source), smoothed(replacement)
    if s.max() < 1e-5:
        return np.zeros_like(replacement), 0.
    active = s > .05 * s.max()
    ratio = float(np.linalg.norm(s[active]) / max(1e-7, np.linalg.norm(t[active])))
    gain = np.clip(s / (t + 1e-7), 0, min(2.3 * ratio, 8.))
    gain = gaussian_filter1d(gain * np.clip((s / s.max() - .002) / .018, 0, 1), 3)
    positions = np.arange(len(gain)) * hop + hop // 2
    for start in range(0, len(replacement), RATE * 10):
        end = min(len(replacement), start + RATE * 10)
        replacement[start:end, 0] *= np.interp(np.arange(start, end), positions, gain)
    return replacement, ratio


def _align(source, replacement, frames, backing):
    warnings = []
    delta = (len(replacement) - len(source)) / RATE
    if abs(delta) > .25:
        warnings.append('duration_mismatch; preserve longer timeline and pad shorter tracks with silence')
    alignment = assess_alignment(source, replacement, RATE)
    alignment.update(converted_duration_delta_s=delta, output_frames=frames)
    aligned = shift_audio(replacement, alignment['applied_shift_samples'], frames).mean(1, keepdims=True)
    source = fit_length(source, frames)
    mono = source.mean(1)
    active = np.abs(mono) > max(float(np.max(np.abs(mono))) * .01, 1e-5)
    def rms(x):
        return float(np.sqrt(np.mean(x[active].astype(np.float64) ** 2))) if active.any() else 0.
    a, b = rms(mono), rms(aligned[:, 0])
    gain = 1.
    if min(a, b) < 1e-5:
        warnings.append('source_or_converted_vocal_effectively_silent')
        if backing:
            aligned.fill(0)
    elif not backing:
        gain = float(np.clip(a / b, .25, 4.))
    if not alignment['consistent']:
        warnings.append('alignment_uncertain; no global shift applied')
    detail = {'alignment': alignment, 'vocal_gain': gain, 'warnings': warnings}
    if backing:
        aligned, detail['envelope_gain'] = _follow_backing(source, aligned)
    return aligned, detail


def mix_stems(cover, sources, converted, output, *, route, roles, mp3_bitrate_kbps):
    output = Path(output)
    master = read_at(cover, RATE)
    original = {k: read_at(p, RATE) for k, p in sources.items()}
    replacements = {k: read_at(p, RATE) for k, p in converted.items()}
    if master.shape[1] != 2 or original['instrumental'].shape[1] != 2:
        raise ValueError('Cover and accompaniment must be stereo')
    for name, wave in original.items():
        if abs(len(wave) - len(master)) / RATE > .1:
            raise ValueError(f'{name} differs from cover by more than 100 ms')
    frames = max(len(master), *(len(w) for w in replacements.values()))
    del master
    bed = fit_length(original['instrumental'], frames)
    dry, final = bed.copy(), bed.copy()
    details, warnings = {}, []
    for role in sorted(set(original) - {'instrumental'}):
        wave = fit_length(original[role], frames)
        dry += wave
        if role not in replacements:
            final += wave
            continue
        aligned, info = _align(original[role], replacements[role], frames, role == 'backing')
        details[role] = info
        warnings.extend(info['warnings'])
        final += aligned * info['vocal_gain']
        filename = 'converted_aligned.wav' if role == roles[0] else 'backing_aligned.wav'
        sf.write(output / filename, aligned, RATE, subtype='FLOAT')
    primary = details[roles[0]]
    report = dict(route=route, converted_stems=list(roles), alignment=primary['alignment'],
                  vocal_gain=primary['vocal_gain'], warnings=warnings, generation_status='succeeded',
                  delivery_requires_review=bool(warnings),
                  duration_policy='preserve longest track; silence padding; no time stretching',
                  subjective_quality='not_listened; human listening required')
    if 'backing' in details:
        report['backing'] = details['backing']
    report['reconstruction'] = export_limited(output / 'reconstruction.wav', dry, RATE)
    report['final'] = export_limited(output / 'final.wav', final, RATE)
    report['final_mp3'] = export_mp3(output / 'final.wav', output / 'final.mp3', bitrate_kbps=mp3_bitrate_kbps)
    return report


def mix_tracks(cover, vocal, instrumental, converted, output, *, mp3_bitrate_kbps=192):
    """Compatibility entry point for one replacement and a prebuilt accompaniment."""
    return mix_stems(cover, {'total': vocal, 'instrumental': instrumental}, {'total': converted},
                     output, route='joint', roles=('total',), mp3_bitrate_kbps=mp3_bitrate_kbps)
