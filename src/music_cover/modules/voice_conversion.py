import shutil
import soundfile as sf
import numpy as np
from ..audio import decode, sha256, inspect_audio
from ..vocal_routing import ROLES, route_for
from ..common.io import write_json
from ..voice_candidates import candidate_seeds
from ..voice import resolve_voice
from .. import fish, rvc, svc, soulx, vevo2, yingmusic

# Only these reference-based models have fixed inference presets.
FIXED_PRESETS = {
    'yingmusic_svc': ('convert_yingmusic', yingmusic.OFFICIAL_STEPS, 44100),
    'soulx_singer_svc': ('convert_soulx', soulx.OFFICIAL_STEPS, soulx.SAMPLE_RATE),
    'vevo2': ('convert_vevo2', vevo2.OFFICIAL_STEPS, vevo2.SAMPLE_RATE),
}
TRAINED = {'fish_diffusion': ('fish', fish), 'rvc': ('rvc', rvc), 'so_vits_svc': ('svc', svc)}
BACKENDS = ('seed_vc', *TRAINED, *FIXED_PRESETS)

ID = '05_voice_conversion'
CONTRACT_VERSION = 10
DEFAULTS = {'timeout_seconds': 10800, 'backend': 'seed_vc', 'mode': 'zero_shot', 'voice_profile': None, 'reference_policy': 'task', 'candidate_count': 3, 'candidate_seeds': None, 'svc': {}, 'rvc': {}, 'fish': {}}
CODE = ['vocal_routing.py', 'vevo2.py', 'backends/vevo2.py', 'backends/vevo2_compat.py', 'soulx.py', 'backends/soulx_singer_svc.py', 'backends/soulx_compat.py', 'yingmusic.py', 'backends/yingmusic_svc.py', 'yingmusic_training/weights.py', 'audio.py', 'voice.py', 'lora.py', 'voice_weights.py', 'voice_candidates.py', 'common/voice_profiles.py', 'common/voice_paths.py', 'backends/seed_vc.py', 'backends/cli.py', 'backends/seed_vc_runtime.py', 'backends/voice_candidates.py', 'backends/voice_metrics.py', 'voice_alignment.py', 'pitch_selection.py', 'pitch_validation.py', 'svc.py', 'backends/so_vits_svc.py', 'backends/svc_contentvec.py', 'rvc.py', 'backends/rvc.py', 'fish.py', 'backends/fish_diffusion.py']
TIMELINE = {'backing_reference': 'reference_excerpt', '*': '{arrangement}_before_alignment'}


def _uses_candidates(c):
    return c.get('mode') in {'finetuned', 'lora'} and c.get('backend', 'seed_vc') not in FIXED_PRESETS


def backends(r, c):
    if r.get('device') == 'mps' and c.get('mode', 'zero_shot') != 'zero_shot':
        raise ValueError('Mac voice conversion supports zero_shot mode')
    return [c.get('backend', 'seed_vc')] + (['voice_metrics'] if _uses_candidates(c) else [])

def requires(r): return ['00_prepare', '04_vocal_separation']
def _voice_inputs(ctx, c, role):
    secondary = role == 'backing'
    r = getattr(ctx, 'request', {})
    profile = (r.get('backing_voice_profile') if secondary else None) or c.get('voice_profile')
    voice = resolve_voice(c['mode'], profile, ctx.root, backend=c['backend'])
    ref = ctx.output('00_prepare', 'reference')
    if secondary and r.get('backing_reference'):
        ref = ctx.root / r['backing_reference']
    result = {'vocals': ctx.output('04_vocal_separation', 'backing' if secondary else 'vocals'),
              'reference': ref, 'checkpoint': voice['checkpoint'], 'model_config': voice['config']}
    if c['backend'] == 'seed_vc' and c['mode'] == 'lora':
        from ..lora import check_reference
        if c['reference_policy'] == 'profile':
            result['task_reference'] = result['reference']
            result['reference'] = voice['reference']
        elif not (secondary and r.get('backing_reference')):
            check_reference(result['reference'], voice['reference'])
        else:
            result['expected_reference'] = voice['reference']
        result['adapter'] = voice['adapter']
        result['validation'] = voice['validation']
    for key in ('profile', 'index', 'index_manifest'):
        if key in voice:
            result[key] = voice[key]
    return result


def inputs(ctx):
    c = {**DEFAULTS, **ctx.config[ID]}
    roles = ROLES[route_for(getattr(ctx, 'request', {}))]
    result = _voice_inputs(ctx, c, roles[0])
    if len(roles) == 2:
        result.update({'secondary/' + k: v for k, v in _voice_inputs(ctx, c, 'backing').items()})
    return result


def params(r, c):
    c = {**DEFAULTS, **c}
    backend = c['backend']
    if backend not in BACKENDS:
        raise ValueError(f'Unsupported voice backend: {backend}')
    if backend in FIXED_PRESETS:
        modes = {'zero_shot', 'lora'} if backend == 'yingmusic_svc' else {'zero_shot'}
        if c['mode'] not in modes:
            raise ValueError(f'Unsupported {backend} mode: {c["mode"]}')
    for name, (key, model) in TRAINED.items():
        if backend == name:
            if c['mode'] != 'finetuned':
                raise ValueError(f'{name} requires finetuned mode')
            if name == 'so_vits_svc' and c['candidate_count'] != 1:
                raise ValueError('so_vits_svc currently requires --voice-candidates 1')
            c[key] = model.validate_settings(c[key])
        elif c[key]:
            raise ValueError(f'{key} settings require the {name} backend')
    if c['reference_policy'] not in {'task', 'profile'}: raise ValueError('Invalid reference_policy')
    if c['reference_policy'] == 'profile' and (backend != 'seed_vc' or c['mode'] != 'lora'):
        raise ValueError('profile reference policy requires Seed-VC LoRA')
    if c['mode'] not in {'zero_shot', 'finetuned', 'lora'}: raise ValueError('Invalid voice mode')
    route = route_for(r)
    if r.get('backing_voice_profile') and c['mode'] == 'zero_shot':
        raise ValueError('Zero-shot backing requires --backing-reference instead of a trained profile')
    if r.get('backing_reference') and c['reference_policy'] == 'profile':
        raise ValueError('Use task reference policy when passing --backing-reference')
    if route == 'backing' and r.get('backing_voice_profile'):
        c['voice_profile'] = str(r['backing_voice_profile'])
    if c['mode'] in {'finetuned', 'lora'} and not c['voice_profile']: raise ValueError('finetuned/lora requires voice_profile')
    if c['mode'] == 'zero_shot':
        c['voice_profile'] = None
    if not _uses_candidates(c):
        c.update(candidate_count=1, candidate_seeds=[r['seed']])
    else:
        c['candidate_seeds'] = candidate_seeds(r['seed'], c['candidate_count'], c['candidate_seeds'])
    steps = r['steps'] if backend == 'seed_vc' else None
    if backend in FIXED_PRESETS:
        steps = FIXED_PRESETS[backend][1]
    return {**c, 'route': route, 'crop_backing': bool(r.get('backing_reference')),
            'reference_duration': r.get('reference_duration', 15), 'steps': steps, 'seed': r['seed'], 'semitones': 0, 'auto_f0': False}


def _convert(ctx, out, i, p):
    operation, _, rate = FIXED_PRESETS.get(p['backend'], ('convert', None, 44100))
    decode(i['vocals'], out / 'source_mono.wav', rate=rate, channels=1)
    if _uses_candidates(p):
        request = {**p, 'source': str(out / 'source_mono.wav'), 'reference': str(i['reference']), 'voice_profile': str(i['profile'])}
        if 'task_reference' in i: request['task_reference_sha256'] = sha256(i['task_reference'])
        write_json(out / 'candidate_request.json', request)
        ctx.execute('seed-vc', 'convert_candidates', out, '--request', out / 'candidate_request.json')
        return {'converted': out / 'converted.wav', 'conversion': out / 'conversion.json', 'candidate_report': out / 'candidates.json'}
    profile = ['--voice-profile', i['profile']] if 'profile' in i else []
    ctx.execute('base', operation, out, '--input', out / 'source_mono.wav', '--reference', i['reference'],
                '--steps', p['steps'], '--seed', p['seed'], '--voice-mode', p['mode'], *profile)
    return {'converted': out / 'converted.wav', 'conversion': out / 'conversion.json'}


def run(ctx, out, i, p):
    roles = ROLES[p.get('route', 'lead')]
    paths = {}
    for n, role in enumerate(roles):
        folder = out / 'secondary' if n else out
        folder.mkdir(parents=True, exist_ok=True)
        inputs = ({k.split('/', 1)[1]: v for k, v in i.items() if k.startswith('secondary/')}
                  if n else {k: v for k, v in i.items() if not k.startswith('secondary/')})
        if role == 'backing':
            ref = folder / 'backing_reference.wav'
            if p.get('crop_backing'):
                meta = decode(inputs['reference'], ref, rate=44100, channels=1, duration=p['reference_duration'])
                if meta['duration_s'] < 1 or meta['rms'] < 1e-5:
                    raise ValueError('Backing reference must have at least one second of audible speech or singing')
                if 'expected_reference' in inputs:
                    from ..lora import check_reference
                    check_reference(ref, inputs['expected_reference'])
            else:
                shutil.copyfile(inputs['reference'], ref)
            inputs['reference'] = paths['backing_reference'] = ref
        if role == 'backing' and inspect_audio(inputs['vocals'])['rms'] < 1e-5:
            if not n:
                raise ValueError('No audible backing vocal for backing-only conversion')
            info = sf.info(inputs['vocals'])
            sf.write(folder / 'converted.wav', np.zeros(info.frames, dtype=np.float32), info.samplerate, subtype='FLOAT')
            write_json(folder / 'conversion.json', {'status': 'silent_backing', 'backend': p['backend']})
            result = {'converted': folder / 'converted.wav', 'conversion': folder / 'conversion.json'}
        else:
            result = _convert(ctx, folder, inputs, p)
        for key, value in result.items():
            secondary = 'converted_backing' if key == 'converted' else 'backing_' + key
            paths[secondary if n else key] = value
    return paths
