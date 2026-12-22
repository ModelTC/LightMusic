"""Lightweight voice-profile resolution. Training packages are never imported here."""
import json
from pathlib import Path
import yaml
from .audio import sha256
from .common.paths import ROOT
from .common.voice_profiles import verified_files
from .common.voice_paths import portable_path

BASE_CHECKPOINT = 'models/Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth'
BASE_CONFIG = 'configs/seed_svc.local.yml'


def merge_voice_config(current, overrides):
    """Keep resume settings, but never inherit another backend's private preset."""
    merged = dict(current)
    if overrides.get('backend', current.get('backend')) != current.get('backend'):
        merged.update(voice_profile=None, reference_policy='task', svc={}, rvc={}, fish={}, candidate_seeds=None,
                      candidate_count=1 if overrides['backend'] in {'so_vits_svc', 'fish_diffusion'} else 3)
    if overrides.get('mode', current.get('mode')) != current.get('mode'):
        merged['reference_policy'] = 'task'
    merged.update(overrides)
    if (merged.get('backend') == 'yingmusic_svc' and overrides.get('voice_profile')
            and merged.get('mode', 'zero_shot') == 'zero_shot'):
        raise ValueError('YingMusic --voice-profile requires --voice-mode lora')
    return merged


def resolve_voice(mode='zero_shot', profile=None, root=ROOT, backend='seed_vc'):
    root = Path(root)
    if backend == 'vevo2':
        from .vevo2 import resolve_voice as resolve_vevo2_voice
        return resolve_vevo2_voice(mode, profile, root)
    if backend == 'soulx_singer_svc':
        from .soulx import resolve_voice as resolve_soulx_voice
        return resolve_soulx_voice(mode, profile, root)
    if backend == 'yingmusic_svc':
        from .yingmusic import resolve_voice as resolve_yingmusic_voice
        return resolve_yingmusic_voice(mode, profile, root)
    if backend == 'fish_diffusion':
        from .fish import resolve_fish_voice
        return resolve_fish_voice(mode, profile, root)
    if backend == 'rvc':
        from .rvc import resolve_rvc_voice
        return resolve_rvc_voice(mode, profile, root)
    if backend == 'so_vits_svc':
        from .svc import resolve_svc_voice
        return resolve_svc_voice(mode, profile, root)
    if backend != 'seed_vc': raise ValueError('Unsupported voice backend: ' + backend)
    if mode == 'lora':
        from .lora import resolve_lora
        result = resolve_lora(profile, root)
        config = yaml.safe_load(result['config'].read_text())
        if config['preprocess_params']['sr'] != 44100 or not config['model_params']['DiT'].get('f0_condition'):
            raise ValueError('LoRA requires 44.1 kHz F0-conditioned Seed-VC')
        return result
    if mode not in {'zero_shot', 'finetuned'}:
        raise ValueError('voice mode must be zero_shot or finetuned')
    result = {'mode': mode, 'backend': 'seed_vc'}
    if mode == 'zero_shot':
        result.update(checkpoint=root / BASE_CHECKPOINT, config=root / BASE_CONFIG)
    else:
        if not profile:
            raise ValueError('finetuned requires --voice-profile; training is never started implicitly')
        path = (root / Path(profile).expanduser()).resolve()
        data = json.loads(path.read_text())
        if data.get('schema_version') != 1 or data.get('backend') != 'seed_vc':
            raise ValueError('Unsupported voice profile schema/backend')
        if data.get('adaptation_scope') not in (None, 'speaker'):
            raise ValueError('Only speaker-level voice profiles are supported')
        result.update(profile=path, voice_id=data['voice_id'], version=data['version'],
                      validation_status=data.get('validation_status', 'unverified'))
        result.update(verified_files(path, data, ('checkpoint', 'config', 'validation')))
    for key in ('checkpoint', 'config'):
        if not result[key].is_file():
            raise FileNotFoundError(result[key])
    config = yaml.safe_load(result['config'].read_text())
    if config['preprocess_params']['sr'] != 44100 or not config['model_params']['DiT'].get('f0_condition'):
        raise ValueError('This singing pipeline requires a 44.1 kHz F0-conditioned Seed-VC model')
    return result


def voice_record(resolved):
    result = {k: v for k, v in resolved.items() if not isinstance(v, Path)}
    portable = resolved.get('backend') in {'seed_vc', 'rvc', 'fish_diffusion', 'yingmusic_svc', 'soulx_singer_svc', 'vevo2'}
    if portable:
        result['path_base'] = 'project'
    for key in ('checkpoint', 'config', 'profile', 'validation', 'index', 'index_manifest', 'adapter', 'reference', 'training'):
        if key in resolved:
            result[key] = {'path': portable_path(resolved[key]) if portable else str(resolved[key]),
                           'sha256': sha256(resolved[key])}
    return result
