from ..audio import decode, sha256
from ..common.io import write_json
from ..voice_candidates import candidate_seeds
from ..voice import resolve_voice
ID = '05_voice_conversion'
CONTRACT_VERSION = 8
DEFAULTS = {'timeout_seconds': 10800, 'backend': 'seed_vc', 'mode': 'zero_shot', 'voice_profile': None, 'reference_policy': 'task', 'candidate_count': 3, 'candidate_seeds': None, 'svc': {}, 'rvc': {}, 'fish': {}}
CODE = ['vevo2.py', 'backends/vevo2.py', 'backends/vevo2_compat.py', 'soulx.py', 'backends/soulx_singer_svc.py', 'backends/soulx_compat.py', 'yingmusic.py', 'backends/yingmusic_svc.py', 'audio.py', 'voice.py', 'lora.py', 'voice_weights.py', 'voice_candidates.py', 'common/voice_profiles.py', 'common/voice_paths.py', 'backends/seed_vc.py', 'backends/cli.py', 'backends/seed_vc_runtime.py', 'backends/voice_candidates.py', 'backends/voice_metrics.py', 'voice_alignment.py', 'pitch_selection.py', 'pitch_validation.py', 'svc.py', 'backends/so_vits_svc.py', 'backends/svc_contentvec.py', 'rvc.py', 'backends/rvc.py', 'fish.py', 'backends/fish_diffusion.py']
TIMELINE = {'*': '{arrangement}_before_alignment'}
def backends(r, c):
    if r.get('device') == 'mps' and c.get('mode', 'zero_shot') != 'zero_shot':
        raise ValueError('Mac voice conversion supports zero_shot mode')
    return [c.get('backend', 'seed_vc')] + (['voice_metrics'] if c.get('mode') in {'finetuned', 'lora'} else [])

def requires(r): return ['00_prepare', '04_vocal_separation']
def inputs(ctx):
    c = {**DEFAULTS, **ctx.config[ID]}
    voice = resolve_voice(c['mode'], c['voice_profile'], ctx.root, backend=c['backend'])
    result = {'vocals': ctx.output('04_vocal_separation', 'vocals'), 'reference': ctx.output('00_prepare', 'reference'),
              'checkpoint': voice['checkpoint'], 'model_config': voice['config']}
    if c['mode'] == 'lora':
        from ..lora import check_reference
        if c['reference_policy'] == 'profile':
            result['task_reference'] = result['reference']
            result['reference'] = voice['reference']
        else:
            check_reference(result['reference'], voice['reference'])
        result['adapter'] = voice['adapter']
        result['validation'] = voice['validation']
    if 'profile' in voice: result['profile'] = voice['profile']
    for key in ('index', 'index_manifest'):
        if key in voice: result[key] = voice[key]
    return result

def params(r, c):
    c = {**DEFAULTS, **c}
    if c['backend'] not in {'seed_vc', 'so_vits_svc', 'rvc', 'fish_diffusion', 'yingmusic_svc', 'soulx_singer_svc', 'vevo2'}: raise ValueError('Unsupported voice backend')
    if c['backend'] in {'yingmusic_svc', 'soulx_singer_svc', 'vevo2'} and c['mode'] != 'zero_shot':
        raise ValueError(c['backend'] + ' requires zero_shot mode')
    if c['backend'] == 'fish_diffusion':
        from ..fish import validate_settings
        if c['mode'] != 'finetuned': raise ValueError('fish_diffusion requires finetuned mode')
        c['fish'] = validate_settings(c['fish'])
    elif c['fish']:
        raise ValueError('fish settings require the fish_diffusion backend')
    if c['backend'] == 'rvc':
        from ..rvc import validate_settings
        if c['mode'] != 'finetuned': raise ValueError('rvc requires finetuned mode')
        c['rvc'] = validate_settings(c['rvc'])
    elif c['rvc']:
        raise ValueError('rvc settings require the rvc backend')
    if c['backend'] == 'so_vits_svc':
        from ..svc import validate_settings
        if c['mode'] != 'finetuned': raise ValueError('so_vits_svc requires finetuned mode')
        if c['candidate_count'] != 1: raise ValueError('so_vits_svc currently requires --voice-candidates 1')
        c['svc'] = validate_settings(c['svc'])
    elif c['svc']:
        raise ValueError('svc settings require the so_vits_svc backend')
    if c['reference_policy'] not in {'task', 'profile'}: raise ValueError('Invalid reference_policy')
    if c['reference_policy'] == 'profile' and c['mode'] != 'lora': raise ValueError('profile reference policy requires LoRA')
    if c['mode'] == 'lora' and c['backend'] != 'seed_vc': raise ValueError('LoRA requires seed_vc')
    if c['mode'] not in {'zero_shot', 'finetuned', 'lora'}: raise ValueError('Invalid voice mode')
    if c['mode'] in {'finetuned', 'lora'} and not c['voice_profile']: raise ValueError('finetuned/lora requires voice_profile')
    if c['mode'] == 'zero_shot':
        c.update(voice_profile=None, candidate_count=1, candidate_seeds=[r['seed']])
    else:
        c['candidate_seeds'] = candidate_seeds(r['seed'], c['candidate_count'], c['candidate_seeds'])
    from ..yingmusic import OFFICIAL_STEPS
    from ..soulx import OFFICIAL_STEPS as SOULX_STEPS
    from ..vevo2 import OFFICIAL_STEPS as VEVO2_STEPS
    steps = VEVO2_STEPS if c['backend'] == 'vevo2' else SOULX_STEPS if c['backend'] == 'soulx_singer_svc' else OFFICIAL_STEPS if c['backend'] == 'yingmusic_svc' else (r['steps'] if c['backend'] == 'seed_vc' else None)
    return {**c, 'steps': steps, 'seed': r['seed'], 'semitones': 0, 'auto_f0': False}


def run(ctx, out, i, p):
    decode(i['vocals'], out / 'source_mono.wav', rate=24000 if p['backend'] in {'soulx_singer_svc', 'vevo2'} else 44100, channels=1)
    if p['mode'] in {'finetuned', 'lora'}:
        request = {**p, 'source': str(out / 'source_mono.wav'), 'reference': str(i['reference']), 'voice_profile': str(i['profile'])}
        if 'task_reference' in i: request['task_reference_sha256'] = sha256(i['task_reference'])
        write_json(out / 'candidate_request.json', request)
        ctx.execute('seed-vc', 'convert_candidates', out, '--request', out / 'candidate_request.json')
        return {'converted': out / 'converted.wav', 'conversion': out / 'conversion.json', 'candidate_report': out / 'candidates.json'}
    extra = ['--voice-mode', p['mode']]
    operation = 'convert_vevo2' if p['backend'] == 'vevo2' else 'convert_soulx' if p['backend'] == 'soulx_singer_svc' else 'convert_yingmusic' if p['backend'] == 'yingmusic_svc' else 'convert'
    ctx.execute('base', operation, out, '--input', out / 'source_mono.wav', '--reference', i['reference'], '--steps', p['steps'], '--seed', p['seed'], *extra)
    return {'converted': out / 'converted.wav', 'conversion': out / 'conversion.json'}
