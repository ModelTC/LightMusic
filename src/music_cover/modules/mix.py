from ..audio import read_at, fit_length
from ..vocal_routing import ROLES, mix_routed, route_for
from ..common.io import write_json
import json
import shutil
import subprocess
from ..audio import sha256
from ..voice_candidates import contained_file, recommend, select_output, render_report
import soundfile as sf
import numpy as np

ID = '06_mix'
CONTRACT_VERSION = 4
DEFAULTS = {'timeout_seconds': 10800, 'mp3_bitrate_kbps': 192}
CODE = ['vocal_routing.py', 'audio.py', 'voice_candidates.py', 'voice_alignment.py', 'voice_mixing.py']
TIMELINE = {'*': '{arrangement}'}
def backends(r, c): return []
def cover_stage(request):
    return '04_vocal_separation' if request.get('arrangement') == 'original' else '03_style_generation'

def requires(r):
    return list(dict.fromkeys([cover_stage(r), '04_vocal_separation', '05_voice_conversion']))
def inputs(ctx):
    result = {'cover': ctx.output(cover_stage(ctx.request), 'cover'), 'vocals': ctx.output('04_vocal_separation', 'vocals'),
              'instrumental': ctx.output('04_vocal_separation', 'instrumental'), 'converted': ctx.output('05_voice_conversion', 'converted'),
              'mix_bed': ctx.output('04_vocal_separation', 'mix_bed')}
    route = route_for(ctx.request)
    if route != 'joint':
        result['backing'] = ctx.output('04_vocal_separation', 'backing')
    if route == 'separate':
        result['converted_backing'] = ctx.output('05_voice_conversion', 'converted_backing')
        if 'backing_candidate_report' in ctx.resolved['05_voice_conversion']:
            result['backing_candidate_report'] = ctx.output('05_voice_conversion', 'backing_candidate_report')
    if 'candidate_report' in ctx.resolved['05_voice_conversion']:
        result.update(ctx.all_outputs('05_voice_conversion', 'candidates/'))
        result['candidate_report'] = ctx.output('05_voice_conversion', 'candidate_report')
    return result
def params(r, c):
    if c['mp3_bitrate_kbps'] not in {128, 160, 192, 224, 256, 320}:
        raise ValueError('mp3_bitrate_kbps must be 128, 160, 192, 224, 256 or 320')
    return {**c, 'route': route_for(r)}


def run(ctx, out, i, p):
    route = p.get('route', 'lead')
    roles = ROLES[route]
    sources = {'instrumental': i['instrumental']}
    if route == 'joint':
        sources['total'] = i['vocals']
    else:
        sources.update(lead=i['vocals'], backing=i['backing'])

    def render(first, folder):
        converted = {roles[0]: first}
        if route == 'separate':
            converted['backing'] = i['converted_backing']
        return mix_routed(i['cover'], sources, converted, folder, mp3_bitrate_kbps=p['mp3_bitrate_kbps'])

    result = render(i['converted'], out)
    result['vocal_routing'] = {'joint': 'converted_total', 'lead': 'converted_lead_retained_backing',
                               'backing': 'retained_lead_converted_backing',
                               'separate': 'converted_lead_converted_backing'}[route]
    if 'backing_candidate_report' in i:
        report = json.loads(i['backing_candidate_report'].read_text())
        chosen = select_output(report['candidates'])
        if not chosen or chosen['audio_sha256'] != sha256(i['converted_backing']):
            raise ValueError('Backing candidate does not match selected audio')
        result['backing']['selected_id'] = chosen['id']
        if not chosen.get('eligible', False):
            result['delivery_requires_review'] = True
    write_json(out / 'mix.json', result)
    frames = result['final']['frames']
    gain = result['final']['master_gain']
    def stereo(path):
        wave = fit_length(read_at(path), frames) * gain
        return np.repeat(wave, 2, axis=1) if wave.shape[1] == 1 else wave
    primary = stereo(out / 'converted_aligned.wav') * result['vocal_gain']
    vocal = stereo(i['vocals']) if route == 'backing' else primary
    if route == 'joint':
        backing = np.zeros_like(vocal)
    elif route == 'backing':
        backing = primary
    elif route == 'separate':
        backing = stereo(out / 'backing_aligned.wav')
    else:
        backing = stereo(i['backing'])
    instrumental = stereo(i['instrumental'])
    sf.write(out / 'vocal_post_gain.wav', vocal, 48000, subtype='FLOAT')
    sf.write(out / 'instrumental_post_gain.wav', instrumental, 48000, subtype='FLOAT')
    sf.write(out / 'backing_post_gain.wav', backing, 48000, subtype='FLOAT')
    residual = read_at(out / 'final.wav') - vocal - instrumental - backing
    sf.write(out / 'mix_residual.wav', residual, 48000, subtype='FLOAT')
    paths = {'final': out / 'final.wav', 'final_mp3': out / 'final.mp3', 'reconstruction': out / 'reconstruction.wav',
            'aligned_vocal': out / 'converted_aligned.wav', 'metrics': out / 'mix.json',
            'vocal_post_gain': out / 'vocal_post_gain.wav', 'instrumental_post_gain': out / 'instrumental_post_gain.wav', 'residual': out / 'mix_residual.wav'}

    if route == 'separate':
        paths['aligned_backing'] = out / 'backing_aligned.wav'
    paths['backing_post_gain'] = out / 'backing_post_gain.wav'
    if 'candidate_report' in i:
        report = json.loads(i['candidate_report'].read_text())
        selected = select_output(report['candidates'])
        recommended = recommend(report['candidates'])
        if (recommended['id'] if recommended else None) != report.get('recommended_id'):
            raise ValueError('Candidate recommendation does not match eligible metrics')
        if selected is None or selected['id'] != report.get('selected_id',report.get('recommended_id')):
            raise ValueError('Default output does not match candidate selection')
        result['candidate_selection'] = {key:report.get(key) for key in ('selected_id','recommended_id','selection_reason','delivery_requires_review')}
        result['delivery_requires_review'] = result['delivery_requires_review'] or not selected.get('eligible',False)
        write_json(out/'mix.json', result)
        if sha256(i['converted']) != selected['audio_sha256']:
            raise ValueError('Canonical converted audio does not match selected candidate')
        for row in report['candidates']:
            if not row.get('audio'): continue
            audio = contained_file(i['candidate_report'].parent, row['audio'])
            if sha256(audio) != row['audio_sha256']: raise ValueError('Candidate audio checksum mismatch')
            folder = out / 'candidates' / row['id']; folder.mkdir(parents=True)
            if row['id'] == selected['id']:
                for name in ('final.wav', 'final.mp3', 'mix.json'): shutil.copy2(out / name, folder / name)
            else:
                try:
                    candidate_mix = render(audio, folder)
                    write_json(folder / 'mix.json', candidate_mix)
                except (ValueError, subprocess.SubprocessError) as error:
                    row.update(mix_status='failed', mix_error=str(error))
                    shutil.rmtree(folder)
                    row['raw_audio'] = row.pop('audio')
                    row.pop('conversion', None)
                    continue
                # Auxiliary alignment files remain available for the selected output at the stage root.
                for name in ('converted_aligned.wav', 'backing_aligned.wav', 'reconstruction.wav'):
                    (folder / name).unlink(missing_ok=True)
            for kind in ('final_wav', 'final_mp3'):
                file = folder / kind.replace('_', '.')
                row[kind] = str(file.relative_to(out)); row[kind + '_sha256'] = sha256(file)
            row['mix_status'] = 'succeeded'
            row['raw_audio'] = row.pop('audio')
            row.pop('conversion', None)
        report['mix_policy'] = 'same accompaniment and mix algorithm; vocal RMS matching and peak limiting computed per candidate'
        report['metric_audio'] = '05 raw converted vocals, before mixing; not full mixture ECAPA'
        write_json(out / 'candidates.json', report)
        render_report(report, out / 'candidates.html', mixed=True)
        paths['candidate_report'] = out / 'candidates.json'
    return paths
