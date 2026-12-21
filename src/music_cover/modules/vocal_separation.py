import json
import shutil
import subprocess

import soundfile as sf

from ..audio import decode
from ..vocal_routing import ROLES, route_for, transpose_track
from ..common.io import write_json
from ..common.resources import requirements

ID = '04_vocal_separation'
DEFAULTS = {'timeout_seconds': 10800}
CODE = ['vocal_routing.py', 'audio.py', 'backends/separator.py', 'backends/lead_duo.py']
TIMELINE = {'*': '{arrangement}'}


def backends(r, c):
    return ['separator'] if route_for(r) == 'joint' else ['separator', 'lead_duo']


def requires(r):
    if r.get('arrangement') == 'original':
        return ['00_prepare', '02_pitch_adaptation']
    return ['03_style_generation']


def inputs(ctx):
    files = {}
    if route_for(ctx.request) != 'joint':
        files.update({str(path.relative_to(ctx.root)): path for path in requirements(ctx.root, 'lead_duo')[1:]})
    if ctx.request.get('arrangement') == 'original':
        files['cover'] = ctx.output('00_prepare', 'source')
        files['plan'] = ctx.output('02_pitch_adaptation', 'plan')
        if str(ctx.request['transpose']) != '0':
            for role in ('vocals', 'instrumental'):
                files[role] = ctx.output('02_pitch_adaptation', f'file:source_separation/{role}.wav')
    else:
        files['cover'] = ctx.output('03_style_generation', 'cover')
    return files


def params(r, c):
    return {**c, 'route': route_for(r), 'arrangement': r.get('arrangement', 'generated')}


def check_transposition_tools():
    if not shutil.which('rubberband'):
        raise ValueError('Original lead transposition requires the Rubber Band R3 CLI on PATH')
    help_text = subprocess.run(['rubberband', '-h'], capture_output=True, text=True, timeout=15)
    options = help_text.stdout + help_text.stderr
    if any(flag not in options for flag in ('--centre-focus', '-3', '--formant')):
        raise ValueError('Rubber Band CLI must support R3, formant preservation and centre focus')
    filters = subprocess.check_output(['ffmpeg', '-hide_banner', '-filters'], text=True, timeout=15)
    if ' rubberband ' not in filters:
        raise ValueError('Original accompaniment transposition requires the FFmpeg rubberband filter')


def shift(source, target, semitones, lead):
    if lead:
        subprocess.run(['rubberband', '-q', '-3', '-F', '--centre-focus', '-p', str(semitones),
                        source, target], check=True)
    else:
        effect = f'rubberband=tempo=1:pitch={2 ** (semitones / 12)}:formant=preserved'
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', source,
                        '-af', effect, '-c:a', 'pcm_f32le', target], check=True)


def run(ctx, out, i, p):
    semitones = json.loads(i['plan'].read_text())['applied_semitones'] if 'plan' in i else 0
    if semitones:
        check_transposition_tools()
    if 'vocals' in i:
        total, instruments = i['vocals'], i['instrumental']
    else:
        decode(i['cover'], out / 'separation_input.wav')
        ctx.execute('separator', 'separate', out, '--input', out / 'separation_input.wav')
        total, instruments = out / 'vocals.wav', out / 'instrumental.wav'
    route = p.get('route', 'lead')
    if route == 'joint':
        stems = [('vocals', total)]
    else:
        ctx.execute('separator', 'lead', out, '--input', total)
        stems = [('vocals', out / 'lead.wav'), ('backing', out / 'backing.wav')]
    tracks = {}
    for role, source in stems + [('instrumental', instruments)]:
        if semitones:
            target = out / f'{role}_transposed.wav'
            transpose_track(source, target, semitones, role == 'vocals')
        elif source.parent != out:
            target = out / source.name
            shutil.copyfile(source, target)
        else:
            target = source
        tracks[role] = target

    bed, rate = sf.read(tracks['instrumental'], dtype='float32', always_2d=True)
    cover = bed.copy()
    retained = ['instrumental']
    for role, _ in stems:
        name = ('total' if route == 'joint' else 'lead') if role == 'vocals' else 'backing'
        wave, sr = sf.read(tracks[role], dtype='float32', always_2d=True)
        if rate != sr or wave.shape != bed.shape:
            raise ValueError(f'Unaligned {role} after transposition')
        cover += wave
        if name not in ROLES[route]:
            bed += wave
            retained.append(name)
    tracks['mix_bed'] = out / 'mix_bed.wav'
    sf.write(tracks['mix_bed'], bed, rate, subtype='FLOAT')
    if 'plan' in i:
        tracks['cover'] = out / 'cover.wav'
        sf.write(tracks['cover'], cover, rate, subtype='FLOAT')
    write_json(out / 'stem_plan.json', {'applied_audio_semitones': semitones, 'route': route,
                                        'converted_stem': ROLES[route][0], 'converted_stems': list(ROLES[route]),
                                        'retained_stems': retained})
    return tracks
