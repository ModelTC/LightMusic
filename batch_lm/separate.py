"""Batched, resident BS-RoFormer + LeadDuo front-end for LightMusic."""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

RATE = 44100
REVISION = 'bs317-hann4-stems-v2'


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
        return h.hexdigest()


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(path)


def decode(src):
    import numpy as np
    data = subprocess.check_output([
        'ffmpeg', '-nostdin', '-hide_banner', '-v', 'error', '-xerror', '-threads', '1',
        '-i', str(src), '-map', '0:a:0', '-ac', '2', '-af',
        'aresample=44100:resampler=soxr:precision=28', '-f', 'f32le', '-'])
    x = np.frombuffer(data, dtype='<f4').reshape(-1, 2)
    if len(x) < RATE or not np.isfinite(x).all():
        raise ValueError(f'Invalid or too short audio: {src}')
    return x


class Separator:
    def __init__(self, solo=False):
        import torch
        import yaml
        from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

        from music_cover.common.paths import ROOT
        from music_cover.common.resources import resource_data
        torch.set_num_threads(3)
        def load(cls, weights, config, duo=False):
            spec = yaml.load(config.read_text(), Loader=yaml.FullLoader)
            if duo:
                spec['model']['use_torch_checkpoint'] = False
            net = cls(**spec['model'])
            net.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
            return net.eval().cuda(), int(spec['audio']['chunk_size'])

        model = ROOT / 'models/separation/model_bs_roformer_ep_317_sdr_12.9755.ckpt'
        lock = json.loads((ROOT / 'configs/separation_model.lock.json').read_text())
        if digest(model) != lock['sha256'] or digest(model.with_suffix('.yaml')) != lock['config_sha256']:
            raise ValueError('Corrupt BS-RoFormer asset')
        self.vocals = load(BSRoformer, model, model.with_suffix('.yaml'))
        self.duo = []
        if not solo:
            from music_cover.backends.lead_duo import MODELS
            directory = ROOT / 'models/LeadDuo'
            for item in resource_data(ROOT, 'lead_duo')['assets']:
                if digest(ROOT / item['path']) != item['sha256']:
                    raise ValueError('Corrupt LeadDuo asset: ' + item['path'])
            sys.path.insert(0, str(directory / 'msst'))
            from models.bs_roformer.bs_roformer import BSRoformer as Duo
            self.duo = [load(Duo, directory / w, directory / cfg, duo=True) for w, cfg in MODELS]

    @staticmethod
    def estimate(pair, x, batch):
        import numpy as np
        import torch
        net, chunk = pair
        pad = chunk // 2
        y = np.pad(x, ((pad, chunk), (0, 0)), mode='reflect')
        total = np.zeros_like(y)
        count = np.zeros(len(y), 'float32')
        hann = np.hanning(chunk).astype('float32')
        starts = range(0, pad + len(x), chunk // 4)
        with torch.inference_mode():
            for j in range(0, len(starts), batch):
                offsets = starts[j:j+batch]
                blocks = np.stack([y[i:i+chunk].T for i in offsets])
                pred = net(torch.from_numpy(blocks).cuda()).float().cpu().numpy()
                if pred.ndim == 4:
                    pred = pred[:, 0]
                n = pred.shape[-1]
                if not chunk-1024 <= n <= chunk or pred.shape != (len(offsets), 2, n):
                    raise RuntimeError(f'Unexpected separation shape {pred.shape}')
                for index, block in enumerate(pred):
                    i = offsets[index]
                    total[i:i+n] += block.T * hann[:n, None]
                    count[i:i+n] += hann[:n]
        cut = slice(pad, pad + len(x))
        if count[cut].min() <= .25:
            raise ValueError('Separation coverage error')
        return total[cut] / count[cut, None]

    def run(self, path, out):
        import numpy as np
        import soundfile as sf
        x = decode(path)
        v = self.estimate(self.vocals, x, 4)
        if not np.isfinite(v).all() or v.std() < 1e-5:
            raise ValueError('Missing or invalid vocals')
        stems = {'total': v}
        if self.duo:
            lead = sum(self.estimate(pair, v, 2) for pair in self.duo) / len(self.duo)
            if not np.isfinite(lead).all():
                raise ValueError('Invalid lead')
            stems['lead'] = lead
        hashes = {}
        for role, data in stems.items():
            target = out.with_suffix('.' + role + '.wav')
            temp = target.with_suffix(f'.{os.getpid()}.wav')
            sf.write(temp, data, RATE, subtype='FLOAT')
            temp.replace(target)
            hashes[role] = digest(target)
        return dict(samples=len(x), seconds=len(x)/RATE, hashes=hashes)


def cached(folder, key, solo=False):
    try:
        info = json.loads((folder / (key + '.json')).read_text())
        roles = ('total',) if solo else ('total', 'lead')
        return (info['revision'] == REVISION and info['source'] == key and info['solo'] == solo
                and all(info['hashes'][role] == digest(folder / f'{key}.{role}.wav') for role in roles))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def process(items, folder, solo=False):
    folder.mkdir(parents=True, exist_ok=True)
    engine = None
    errors = 0
    for i, (name, key) in enumerate(items, 1):
        start = time.time()
        try:
            if cached(folder, key, solo):
                print('cached', name, flush=True)
                continue
            if engine is None:
                engine = Separator(solo)
            if digest(name) != key:
                raise ValueError('Input changed')
            print(time.strftime('%T'), 'separate', i, '/', len(items), name, flush=True)
            wav = folder / (key + '.wav')
            info = engine.run(name, wav)
            info.update(solo=solo, revision=REVISION, source=key)
            publish(folder / (key + '.json'), info)
            print(time.strftime('%T'), 'READY', name, round(time.time()-start, 1), flush=True)
        except Exception:
            errors += 1
            print('FAILED', name, flush=True)
            traceback.print_exc()
    return errors


if __name__ == '__main__':
    plan, folder = map(Path, sys.argv[1:3])
    sys.exit(int(bool(process(json.loads(plan.read_text()), folder, "--solo" in sys.argv[3:]))))
