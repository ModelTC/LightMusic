import json
from ..pitch_selection import load_pitch
from ..pitch_validation import compare_conversion, evaluate
from ..vocal_routing import route_for
from ..common.io import write_json, artifact_paths
ID = '10_evaluation'
CONTRACT_VERSION = 4
DEFAULTS = {'timeout_seconds': 10800, 'pitch_check': True, 'voice_check': False}
CODE = ['vocal_routing.py', 'audio.py', 'common/validation.py', 'common/review_audio.py', 'backends/evaluation.py', 'backends/voice_metrics.py', 'voice_alignment.py', 'voice_candidates.py', 'backends/analysis.py', 'backends/rmvpe.py', 'pitch.py', 'pitch_selection.py', 'pitch_validation.py']
TIMELINE = {'*': '{arrangement}'}
def backends(r, c): return ['analysis'] + (['rmvpe'] if c['pitch_check'] and str(r['transpose']) != '0' else []) + (['voice_metrics'] if c.get('voice_check') else [])
def requires(r):
    return ['00_prepare', '02_pitch_adaptation', '04_vocal_separation', '06_mix'] + (['07_stem_separation', '08_final_score', '09_stem_midi'] if r['review'] else [])
def inputs(ctx):
    route = route_for(ctx.request)
    converted = ctx.resolved.get('05_voice_conversion', {})
    result = {'original': ctx.output('00_prepare', 'source'), 'final': ctx.output('06_mix', 'final'),
              'final_mp3': ctx.output('06_mix', 'final_mp3'), 'metrics': ctx.output('06_mix', 'metrics')}
    if 'candidate_report' in ctx.resolved['06_mix']:
        result['candidate_report'] = ctx.output('06_mix', 'candidate_report')
    if ctx.config[ID]['pitch_check'] and str(ctx.request['transpose']) != '0':
        result.update(before=ctx.output('04_vocal_separation', 'vocals'), after=ctx.output('06_mix', 'aligned_vocal'),
                      source_f0=ctx.output('02_pitch_adaptation', 'source_f0'), plan=ctx.output('02_pitch_adaptation', 'plan'))
        if route in ('backing', 'separate'):
            result['backing_before'] = ctx.output('04_vocal_separation', 'backing')
            if route == 'separate':
                result['backing_after'] = ctx.output('06_mix', 'aligned_backing')
            else:
                # Source F0 follows the melody. Check pitch adaptation against the retained
                # lead and the conversion itself against the original backing.
                result['backing_after'] = result['after']
                result['after'] = ctx.output('06_mix', 'vocal_post_gain')
    if ctx.request['review']:
        result.update(ctx.all_outputs('07_stem_separation', 'stems/'))
        result.update(ctx.all_outputs('09_stem_midi', 'midi/'))
        result.update(ctx.all_outputs('08_final_score', 'final_score/'))
    if ctx.config[ID].get('voice_check'):
        result.update(voice_source=ctx.output('04_vocal_separation', 'vocals'),
                      voice_converted=ctx.output('06_mix', 'aligned_vocal'),
                      voice_reference=ctx.output('00_prepare', 'reference'))
        if route == 'backing':
            result.update(voice_source=ctx.output('04_vocal_separation', 'backing'),
                          voice_reference=converted['backing_reference'])
        elif route == 'separate':
            result.update(backing_voice_source=ctx.output('04_vocal_separation', 'backing'),
                          backing_voice_converted=ctx.output('06_mix', 'aligned_backing'),
                          backing_voice_reference=converted['backing_reference'])
            backing_conversion = converted.get('backing_conversion', converted.get('conversion_backing'))
            if backing_conversion:
                result['backing_conversion'] = backing_conversion
        conversion = converted.get('conversion')
        if conversion: result['conversion'] = conversion
    return result
def params(r, c):
    if not isinstance(c['pitch_check'], bool): raise ValueError('pitch_check must be true or false')
    if not isinstance(c.get('voice_check', False), bool): raise ValueError('voice_check must be true or false')
    return {**c, 'route': route_for(r), 'review': r['review'],
            'task_reference_for_secondary_profile': bool(r.get('backing_voice_profile') and not r.get('backing_reference')),
            'pitch_check': c['pitch_check'] and str(r['transpose']) != '0'}


def run(ctx, out, i, p):
    if p['pitch_check']:
        tracks = {k: str(i[k]) for k in ('before', 'after', 'backing_before', 'backing_after') if k in i}
        write_json(out / 'pitch_request.json', {'tracks': tracks})
        ctx.execute('seed-vc', 'pitch', out, '--request', out / 'pitch_request.json')
    request = {key: str(i[key]) for key in ('original', 'final', 'final_mp3', 'metrics')}
    request['review'] = p['review']
    if p['review']:
        request.update(stems=str(i['stems/stems.json'].parent), midi=str(i['midi/midi.json'].parent))
    write_json(out / 'evaluation_request.json', request)
    ctx.execute('separator', 'evaluate', out, '--request', out / 'evaluation_request.json')
    if p.get('voice_check'):
        evaluation = json.loads((out / 'evaluation.json').read_text())
        for prefix in (['', 'backing_'] if 'backing_voice_source' in i else ['']):
            folder = out / 'backing' if prefix else out
            request_voice = {k: str(i[prefix + 'voice_' + k]) for k in ('source', 'converted', 'reference')}
            if prefix + 'conversion' in i:
                conversion = i[prefix + 'conversion']
                if prefix and json.loads(conversion.read_text()).get('status') == 'silent_backing':
                    evaluation['backing_voice_conversion'] = {'evaluation_status': 'skipped', 'reason': 'silent_backing'}
                    continue
                request_voice['conversion'] = str(conversion)
            write_json(folder / 'voice_request.json', request_voice)
            ctx.execute('seed-vc', 'evaluate_voice', folder, '--request', folder / 'voice_request.json')
            diagnostic = json.loads((folder / 'voice_conversion_evaluation.json').read_text())
            if (prefix or p.get('route') == 'backing') and p.get('task_reference_for_secondary_profile'):
                diagnostic['reference_independence'] = 'task_reference_fallback; not a verified backing target'
                write_json(folder / 'voice_conversion_evaluation.json', diagnostic)
            evaluation[prefix + 'voice_conversion'] = diagnostic
        write_json(out / 'evaluation.json', evaluation)
    if p['pitch_check']:
        adherence = evaluate(load_pitch(i['source_f0']), load_pitch(out / 'before_f0.npz'),
                             load_pitch(out / 'after_f0.npz'), json.loads(i['plan'].read_text()))
        if 'backing_before' in i:
            backing = compare_conversion(load_pitch(out / 'backing_before_f0.npz'),
                                         load_pitch(out / 'backing_after_f0.npz'))
            if p['route'] == 'backing':
                adherence['voice_conversion'] = backing
                adherence['converted_stem'] = 'backing'
            else:
                adherence['backing_conversion'] = backing
            adherence['status'] = ('verified' if all(v['status'] == 'verified' for v in
                (adherence['generation'], adherence['voice_conversion'], backing)) else 'needs_review')
        write_json(out / 'pitch_adherence.json', adherence)
        evaluation = json.loads((out / 'evaluation.json').read_text())
        evaluation['pitch_adherence'] = adherence
        write_json(out / 'evaluation.json', evaluation)
    if 'candidate_report' in i:
        evaluation = json.loads((out / 'evaluation.json').read_text())
        evaluation['voice_candidates'] = json.loads(i['candidate_report'].read_text())
        write_json(out / 'evaluation.json', evaluation)
    return artifact_paths(out)
