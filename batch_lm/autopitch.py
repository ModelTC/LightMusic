"""Measure the common total-vocal track once, before loading either VC backend."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from .separate import cached, digest, publish


def recommend(plan):
    # Explicit batch auto matches the listening experiment, also for speech references.
    chosen = plan['recommended_semitones']
    return dict(requested='auto', recommended_semitones=chosen,
                applied_semitones=chosen if chosen is not None else 0,
                confidence=plan['confidence'], status=plan['status'],
                policy='apply_recommendation', algorithm=plan['algorithm'])


def run(request):
    from music_cover.backends.rmvpe import pitch
    from music_cover.pitch_selection import choose, load_pitch

    tmp = request.parent
    payload = json.loads(request.read_text())
    cache = Path(payload['cache'])
    config = payload['pitch']
    if digest(config['reference']) != config['reference_sha256']:
        raise ValueError('Pitch reference changed')
    pending = set(payload['keys'])
    deadline = time.monotonic() + payload['wait']
    tracks = {'reference': config['reference']}
    while pending:
        for key in list(pending):
            if cached(cache, key, payload['solo']):
                tracks[key] = str(cache / (key + '.total.wav'))
                pending.remove(key)
        if time.monotonic() >= deadline:
            break
        if pending:
            time.sleep(2)
    inputs = tmp / 'tracks.json'
    publish(inputs, {'tracks': tracks})
    pitch(SimpleNamespace(request=inputs, output=tmp, device='cuda'))
    reference = load_pitch(tmp/'reference_f0.npz')
    results = {}
    for key in payload['keys']:
        if key not in tracks:
            continue  # The conversion worker reports missing input against the affected song.
        source = load_pitch(tmp / f'{key}_f0.npz')
        result = recommend(choose(source, [reference], 'auto', config['config']))
        results[key] = dict(config, **result)
        print(key, result, flush=True)
    publish(tmp/'plans.json', results)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
