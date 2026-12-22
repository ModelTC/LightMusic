"""Bridge the 44.1 kHz batch stems and the native YingMusic session."""

from pathlib import Path

import numpy as np
import soundfile as sf

from music_cover.audio import fit_length
from music_cover.yingmusic import (
    LOCK,
    OFFICIAL_STEPS,
    resolve_voice,
    validate_reference,
)

from .separate import RATE, digest


def voice_config(args, root):
    if not args.yingmusic_reference:
        raise ValueError('YingMusic 需要 --yingmusic-reference 指定音色参考')
    reference = args.yingmusic_reference.expanduser().resolve()
    ref = validate_reference(reference)
    official = resolve_voice('zero_shot', None, root)['checkpoint'].resolve()
    model = Path(args.model_path).expanduser().resolve() if args.model_path else official
    adapter = args.yingmusic_adapter
    hashes = {'model': digest(model), 'reference': ref['sha256'], 'assets_lock': digest(root / LOCK)}
    if adapter:
        adapter = adapter.expanduser().resolve()
        hashes['adapter'] = digest(adapter)
    return {
        'backend': 'yingmusic_svc',
        'solo': args.solo,
        'speaker': None,
        'model': str(model),
        'checkpoint': str(model) if model != official else None,
        'reference': str(reference),
        'adapter': str(adapter) if adapter else None,
        'hashes': hashes,
        'settings': {
            'steps': OFFICIAL_STEPS,
            'seed': 42,
            'inference_cfg_rate': 0.7,
            'fp16': True,
            'semitones': 0,
            'auto_f0_adjust': False,
        },
        'audit_dir': str(args.audit_dir.expanduser().resolve()) if args.audit_dir else None,
    }


class Converter:
    def __init__(self, voice, workspace):
        from music_cover.backends.yingmusic_svc import YingMusicSession

        self.session = YingMusicSession(Path(voice['reference']), workspace, seed=voice['settings']['seed'])
        weights = voice['adapter'] or voice['checkpoint']
        selected = self.session.select(Path(weights) if weights else None)
        if selected['checkpoint']['sha256'] != voice['hashes']['model'] or selected.get('adapter', {}).get(
            'sha256'
        ) != voice['hashes'].get('adapter'):
            raise ValueError('YingMusic weights changed after preflight or do not match the selected flag')
        self.reference_hash = voice['hashes']['reference']
        self.paths = {'reference': voice['reference'], 'adapter': voice['adapter']}

    def infer(self, source, output, settings, seed):
        samples, rate = sf.read(source, dtype='float32', always_2d=True)
        if rate != RATE:
            raise ValueError(f'Expected a 44.1 kHz stem: {source}')
        signal = samples.mean(axis=1)
        if np.sqrt(np.mean(signal**2)) < 1e-5:
            sf.write(output, np.zeros_like(signal), RATE, subtype='FLOAT')
            return {'wall_seconds': 0.0, 'details': dict(self.paths, native={'status': 'silent'})}
        mono = output.parent / 'mono.wav'
        sf.write(mono, signal, RATE, subtype='FLOAT')
        native = output.parent / 'native.wav'
        info = self.session.convert(mono, native)
        if info['reference_sha256'] != self.reference_hash:
            raise ValueError('YingMusic reference changed after preflight')
        if seed != info['seed'] or any(info[key] != value for key, value in settings.items()):
            raise ValueError('YingMusic inference settings differ from the batch plan')
        dry, rate = sf.read(native, dtype='float32', always_2d=True)
        delta = len(samples) - len(dry)
        if rate != RATE or dry.shape[1] != 1 or abs(delta) > 1024:
            raise ValueError(f'Unexpected YingMusic output for {source}: {dry.shape}, {rate} Hz')
        # Preserve the start time. Native mel framing can leave a partial hop at the end.
        sf.write(output, fit_length(dry, len(samples)), RATE, subtype='FLOAT')
        return {
            'wall_seconds': info['inference_seconds'],
            'details': dict(self.paths, tail_adjustment_frames=delta, native=info),
        }
