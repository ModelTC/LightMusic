"""One persistent LightMusic conversion backend per process."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import soundfile as sf

from music_cover.vocal_routing import ROLES, mix_routed, transpose_track

from .separate import RATE, cached, decode, digest, publish


def load_engines(cfg, stack):
    # Both voices use the same backend context, including SVC's temporary working directory.
    if cfg['backend'] == 'rvc':
        from music_cover.backends import rvc as backend
        stack.enter_context(backend.runtime())
        option = 'index'
    elif cfg['backend'] == 'yingmusic_svc':
        from . import yingmusic as backend
    else:
        from music_cover.backends import so_vits_svc as backend
        workspace = stack.enter_context(tempfile.TemporaryDirectory(prefix='lm_runtime_'))
        stack.enter_context(backend.runtime(workspace))
        option = 'speaker'

    def load(voice):
        if cfg['backend'] == 'yingmusic_svc':
            work = stack.enter_context(tempfile.TemporaryDirectory(prefix='lm_yingmusic_'))
            return backend.Converter(voice, Path(work)), voice
        spec = json.loads(Path(voice['config']).read_text())
        model = backend.Converter(Path(voice['model']), spec, voice[option])
        return model, voice

    primary = load(cfg)
    backing = load(cfg['backing']) if 'backing' in cfg else primary
    return {'total': primary, 'lead': primary, 'backing': backing}


def validate(path, samples):
    stream = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
        'stream=sample_rate,channels,codec_name,bit_rate', '-of', 'json', str(path)]))['streams'][0]
    if (stream['codec_name'], int(stream['sample_rate']), stream['channels'],
            int(stream['bit_rate'])) != ('mp3', 48000, 2, 320000):
        raise ValueError(f'Unexpected MP3 metadata: {stream}')
    raw = subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-xerror',
                                   '-i', str(path), '-map', '0:a:0', '-f', 'f32le', '-'])
    audio = np.frombuffer(raw, dtype='<f4').reshape(-1, 2)
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio**2)))
    # libmp3lame may retain up to 47 trailing samples on very short last frames.
    if abs(len(audio) - samples * 48000/RATE) > 48:
        raise ValueError(f'MP3 length mismatch: {samples}/44100 vs {len(audio)}/48000')
    if not np.isfinite(audio).all() or rms < 1e-5:
        raise ValueError('Silent or nonfinite MP3')
    return dict(seconds=len(audio)/48000, peak=peak, rms=rms, bitrate=320000)


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.part')
    try:
        shutil.copyfile(src, tmp)
        key = digest(src)
        if digest(tmp) != key:
            raise IOError(f'Copy verification failed: {dst}')
        tmp.replace(dst)
        return key
    finally:
        tmp.unlink(missing_ok=True)


def prepare_stems(src, key, folder, work, route, shift):
    if digest(src) != key or not cached(folder, key, route == 'joint'):
        raise ValueError('Input or cached stems failed verification')
    full = decode(src)
    frames = len(full)
    sf.write(work/'original.wav', full, RATE, subtype='FLOAT')

    def read(role):
        path = folder / f'{key}.{role}.wav'
        data, rate = sf.read(path, dtype='float32', always_2d=True)
        if rate != RATE or data.shape != full.shape:
            raise ValueError(f'{role} length/rate mismatch')
        return data

    total = read('total')
    sources = {'instrumental': work/'instrumental.wav'}
    sf.write(sources['instrumental'], full-total, RATE, subtype='FLOAT')
    if route == 'joint':
        sources['total'] = folder / f'{key}.total.wav'
    else:
        sources.update(lead=folder / f'{key}.lead.wav', backing=work/'backing.wav')
        sf.write(sources['backing'], total-read('lead'), RATE, subtype='FLOAT')
    if shift:
        for role, path in sources.items():
            target = work / f'{role}_transposed.wav'
            transpose_track(path, target, shift, role in ('lead', 'total'))
            sources[role] = target
    return frames, sources


def render(engines, cfg, job, folder, work):
    start = time.monotonic()
    src, key = Path(job['src']), job['source']
    if job['pitch'] is None:
        raise ValueError('No verified source available for automatic pitch selection')
    shift = job['pitch']['applied_semitones']
    route = cfg['route']
    frames, sources = prepare_stems(src, key, folder, work, route, shift)
    converted, reports = {}, {}
    for role in ROLES[route]:
        engine, settings = engines[role]
        part = work / role
        part.mkdir()
        out = part / 'converted.wav'
        info = engine.infer(sources[role], out, settings['settings'], 42)
        audio = sf.info(out)
        if audio.frames != frames or audio.samplerate != RATE:
            raise ValueError(f'{role} conversion length/rate mismatch')
        converted[role] = out
        reports[role] = dict(source_sha256=digest(sources[role]), converted_sha256=digest(out),
                             model=settings['model'], hashes=settings['hashes'], speaker=settings['speaker'],
                             settings=settings['settings'], inference_s=info['wall_seconds'],
                             **info.get('details', {}))
    mix = mix_routed(work/'original.wav', sources, converted, work, mp3_bitrate_kbps=320)
    silent = 'source_or_converted_vocal_effectively_silent'
    # A silent second stem should not drop an otherwise valid converted lead.
    optional_silence = (route == 'separate' and silent in mix['backing']['warnings'])
    if mix['warnings'].count(silent) > int(optional_silence):
        raise ValueError('Missing primary vocal signal')
    final = work/'final.mp3'
    stats = validate(final, frames)
    if stats['peak'] >= .999:
        from music_cover.audio import export_mp3
        audio, rate = sf.read(work/'final.wav', dtype='float32')
        sf.write(work/'safe.wav', audio*(.90/stats['peak']), rate, subtype='PCM_24')
        export_mp3(work/'safe.wav', final, bitrate_kbps=320)
        stats = validate(final, frames)
        if stats['peak'] >= .999:
            raise ValueError('MP3 decode peak too high')
    notes = list(mix['warnings'])
    if frames < RATE * 60:
        notes.append('short_source')
    if job['pitch'].get('status') in ('insufficient_source', 'insufficient_reference'):
        notes.append('insufficient_pitch_data_kept_original')
    if cfg['audit_dir']:
        for role, path in converted.items():
            raw = Path(cfg['audit_dir']) / cfg['backend'] / route / role / f'{key}.wav'
            copy_verified(path, raw)
    dest = Path(job['dest'])
    sha = copy_verified(final, dest)
    result = dict(job, solo=cfg['solo'], status='ok', mp3_sha256=sha, **stats,
                  model=cfg['model'], model_sha256=cfg['hashes']['model'],
                  route=route, converted=reports, backing_alignment=mix.get('backing'),
                  backing_model=reports.get('backing', {}).get('model'),
                  warnings=notes, frames=frames,
                  shift_ms=mix['alignment']['applied_shift_samples']/48,
                  alignment=mix['alignment']['status'], vocal_gain=mix['vocal_gain'],
                  inference_s=sum(x['inference_s'] for x in reports.values()), elapsed_s=time.monotonic()-start)
    publish(Path(job['report']), result)
    Path(job['report']).with_suffix('.error.json').unlink(missing_ok=True)
    print(time.strftime('%T'), 'DONE', dest.name, round(result['elapsed_s'], 1),
          notes, flush=True)


def process(plan):
    folder = Path(plan['cache'])
    cfg = plan['cfg']
    pending = list(plan['jobs'])
    deadline = time.monotonic()+plan['wait']
    failures = 0
    with ExitStack() as stack:
        engines = load_engines(cfg, stack)
        if 'backing' in cfg:
            other = cfg['backing']
            print('BACKING_OK', other['model'], other['hashes']['model'], flush=True)
        print('MODEL_OK', cfg['model'], cfg['hashes']['model'], flush=True)
        while pending:
            ready = next((j for j in pending if (folder/(j['source']+'.json')).is_file()), None)
            if ready is None and time.monotonic() < deadline:
                time.sleep(3)
                continue
            job = ready or pending[0]
            pending.remove(job)
            try:
                print(time.strftime('%T'), 'START', job['src'], 'remaining', len(pending), flush=True)
                with tempfile.TemporaryDirectory(prefix='lm_mix_') as tmp:
                    render(engines, cfg, job, folder, Path(tmp))
            except Exception as exc:
                failures += 1
                print('FAILED', job['src'], flush=True)
                traceback.print_exc()
                publish(Path(job['report']).with_suffix('.error.json'),
                        dict(job, status='failed', error=str(exc)))
    return failures


if __name__ == '__main__':
    sys.exit(int(bool(process(json.loads(Path(sys.argv[1]).read_text())))))
