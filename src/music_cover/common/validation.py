"""Model-free validation shared by evaluation, delivery and the independent verifier."""
import hashlib
from contextlib import ExitStack
import json
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import numpy as np
import soundfile as sf

from ..audio import sha256 as digest
from .review_audio import LEAF_ROLES, RATE


class Links(HTMLParser):

    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attributes):
        self.targets += [v for (k, v) in attributes if k in {'href', 'src'} and v]

def verify_components(final_path, root, midi_root):
    import mido
    import pretty_midi
    (final_path, root, midi_root) = map(Path, (final_path, root, midi_root))
    stems = json.loads((root / 'stems.json').read_text())
    if digest(final_path) != stems['input_final_sha256']:
        raise ValueError('The separated stems were made from a different mix')
    roles = stems['leaf_sum_roles']
    if sorted(roles) != sorted(LEAF_ROLES):
        raise ValueError('Incorrect or duplicate reconstruction stems')
    for role, spec in stems['stems'].items():
        path = root / spec['path']
        info = sf.info(path)
        if (info.samplerate, info.channels, info.frames, info.subtype) != (RATE, 2, stems['frames'], 'FLOAT'):
            raise ValueError(f'Invalid audio format or length for {role}')
        if digest(path) != spec['sha256']:
            raise ValueError(f'Stem checksum mismatch for {role}')

    maximum = squared_error = 0.0
    count = 0
    with ExitStack() as files:
        readers = [files.enter_context(sf.SoundFile(root / stems['stems'][role]['path'])) for role in roles]
        final = files.enter_context(sf.SoundFile(final_path))
        if not final.frames or final.frames != stems['frames'] or final.channels != 2 or final.samplerate != RATE:
            raise ValueError('Stem timeline does not match the final mix')
        for reference in final.blocks(blocksize=65536, dtype='float64', always_2d=True):
            parts = [stream.read(len(reference), dtype='float64', always_2d=True) for stream in readers]
            if any(x.shape != reference.shape for x in parts):
                raise ValueError('Truncated reconstruction stem')
            error = np.sum(parts, axis=0) - reference
            if not np.isfinite(error).all():
                raise ValueError('Non-finite samples in stems or final mix')
            maximum = max(maximum, float(np.max(np.abs(error))))
            squared_error += float(np.sum(error ** 2))
            count += error.size
    if maximum >= 2e-6:
        raise ValueError(f'Stem reconstruction error {maximum}')
    midi_summary = json.loads((midi_root / 'midi.json').read_text())
    midi_counts = {}
    for (role, spec) in midi_summary['tracks'].items():
        path = midi_root / spec['file']
        parsed = pretty_midi.PrettyMIDI(str(path))
        notes = [n for instrument in parsed.instruments for n in instrument.notes]
        if len(notes) != spec['notes']:
            raise ValueError(role)
        if not abs(mido.MidiFile(path).length - stems['duration_s']) < 0.002:
            raise ValueError(role)
        if not all((0 <= n.start < n.end <= stems['duration_s'] + 0.002 for n in notes)):
            raise ValueError(role)
        if role == 'drums_onsets' and any(not i.is_drum for i in parsed.instruments):
            raise ValueError(role)
        midi_counts[role] = len(notes)
    if not midi_counts['lead_vocals']:
        raise ValueError('Lead MIDI unexpectedly empty')
    if not midi_counts['arrangement_estimate']:
        raise ValueError("Arrangement MIDI unexpectedly empty")
    return {'technical_validation': 'passed', 'duration_s': stems['duration_s'], 'audio_stems': len(stems['stems']), 'leaf_stems': len(roles), 'reconstruction_max_abs_error': maximum, 'reconstruction_rms_error': (squared_error / count) ** 0.5, 'midi_note_counts': midi_counts, 'empty_midi_tracks': [role for (role, count) in midi_counts.items() if not count], 'subjective_quality': 'awaiting_human_review'}

def verify_delivery(deliver, review=True):
    deliver = Path(deliver).resolve()
    checks = json.loads((deliver / 'checks.json').read_text())
    from ..audio import inspect_audio
    for (name, key) in [('final.wav', 'final'), ('final.mp3', 'final_mp3')]:
        metadata = inspect_audio(deliver / name)
        if metadata['sha256'] != checks[key]['sha256']:
            raise ValueError(name)
        if (metadata['sample_rate'], metadata['channels']) != (RATE, 2):
            raise ValueError(name)
        if not abs(metadata['duration_s'] - checks['final']['duration_s']) < 0.1:
            raise ValueError(name)
    route = checks.get('route')
    if route is None and checks.get('vocal_routing') == 'converted_lead_retained_backing':
        route = 'lead'
    if 'dry_vocal_sha256' in checks:
        dry = ['vocals_before.wav', 'vocals_after.wav']
        if route == 'separate':
            dry.append('backing_after.wav')
        for name in dry:
            if digest(deliver / name) != checks['dry_vocal_sha256'][name]:
                raise ValueError(f'Delivered {name} differs from upstream vocal')
    result = {'technical_validation': 'passed', 'subjective_quality': 'awaiting_human_review'}
    if route is not None:
        from ..audio import read_at, fit_length
        frames = checks['final']['frames']
        gain = checks['final']['master_gain']
        if route not in ('lead', 'backing', 'joint', 'separate'):
            raise ValueError(f'Invalid vocal route: {route}')
        components = {
            'instrumental': ('instrumental.wav', 1),
            'vocal': ('vocals_after.wav', checks['vocal_gain']),
            'backing': ('backing.wav', 1),
        }
        if route == 'joint':
            components['backing'] = (None, 0)
        elif route == 'backing':
            components['backing'] = components['vocal']
            components['vocal'] = ('lead.wav', 1)
        elif route == 'separate':
            components['backing'] = ('backing_after.wav', 1)
        total = read_at(deliver / 'mix_residual.wav')
        if total.shape != (frames, 2):
            raise ValueError('Invalid mix residual shape')
        for role, (filename, scale) in components.items():
            actual = read_at(deliver / f'{role}_post_gain.wav')
            if filename is None:
                expected = 0  # Joint vocals already include backing.
            else:
                source = read_at(deliver / filename)
                if filename == 'vocals_after.wav' and source.shape != (frames, 1):
                    raise ValueError('Delivered vocals_after.wav has the wrong dimensions')
                expected = fit_length(source, frames) * (gain * scale)
            if actual.shape != (frames, 2) or not np.allclose(actual, expected, rtol=0, atol=2e-6):
                raise ValueError(f'Delivered {role} differs from its post-gain stem ({filename})')
            total += actual
        if not np.allclose(total, read_at(deliver / 'final.wav'), rtol=0, atol=2e-6):
            raise ValueError('Lead, backing, instrumental and residual do not reconstruct final')
        result['post_gain_roles_verified'] = True
    if review:
        root = deliver / 'review'
        manifest = json.loads((root / 'manifest.json').read_text())
        for (rel, item) in manifest['files'].items():
            path = (root / rel).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError(rel)
            if not (path.is_file() and path.stat().st_size == item['bytes']):
                raise ValueError(rel)
            if digest(path) != item['sha256']:
                raise ValueError(f'Hash mismatch: {rel}')
        result.update(verify_components(deliver / 'final.wav', root, root))
        if result.get('post_gain_roles_verified'):
            for top, leaf in [('vocal', 'lead_vocals'), ('backing', 'backing_vocals'), ('instrumental', 'instrumental')]:
                actual = read_at(root / 'audio' / f'{leaf}.wav')
                expected = read_at(deliver / f'{top}_post_gain.wav')
                if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=2e-6):
                    raise ValueError(f'Review stem {leaf} differs from delivered {top} stem')
        result['checked_payload_files'] = len(manifest['files'])
        with zipfile.ZipFile(root / 'midi_bundle.zip') as archive:
            if archive.testzip() is not None:
                raise ValueError('Corrupt MIDI archive')
            for name in archive.namelist():
                if not (root / name).resolve().is_relative_to(root.resolve()):
                    raise ValueError('MIDI archive path escapes review directory')
                if hashlib.sha256(archive.read(name)).hexdigest() != digest(root / name):
                    raise ValueError(name)
    pages = sorted(deliver.rglob('*.html'))
    for page in pages:
        parser = Links()
        parser.feed(page.read_text())
        for target in parser.targets:
            url = urlsplit(target)
            if not url.scheme and url.path:
                path = (page.parent / unquote(url.path)).resolve()
                if not (path.is_relative_to(deliver) and path.is_file()):
                    raise ValueError(str(path))
    return result
