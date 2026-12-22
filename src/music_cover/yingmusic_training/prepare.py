"""Extract frozen YingMusic-SVC features from one speaker's WAV or FLAC clips."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from ..audio import read_at, sha256
from ..common.io import identity, write_json
from .dataset import (
    CONTEXT_FRAMES,
    HOP,
    SAMPLE_RATE,
    FeatureDataset,
    digest,
    validate_features,
)


def clips(directory):
    paths = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.wav', '.flac'))
    if len(paths) < 2:
        raise ValueError('Provide at least two distinct WAV or FLAC clips from one speaker')
    lengths = []
    for path in paths:
        info = sf.info(path)
        if not 1 <= info.duration <= 25:
            raise ValueError(f'Use clips between 1 and 25 seconds: {path}')
        lengths.append(round(info.duration * SAMPLE_RATE) // HOP)
    if max(lengths) + min(lengths) >= CONTEXT_FRAMES:
        raise ValueError('Add a shorter prompt or split long clips to fit the 30-second YingMusic context')
    return paths


def extract(session, waveform):
    import torch
    import torchaudio

    _, semantic, pitch, _, camp, mel, _ = session.bundle
    with torch.no_grad():
        x = torch.from_numpy(waveform).unsqueeze(0).to(session.device)
        speech = torchaudio.functional.resample(x, SAMPLE_RATE, 16000)
        content = semantic(speech)
        spectra = mel(x)
        fb = torchaudio.compliance.kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
        style = camp((fb - fb.mean(dim=0, keepdim=True)).unsqueeze(0))
        values = {
            'mel': spectra[0].cpu().numpy(),
            'whisper': content[0].cpu().numpy(),
            'f0': pitch(speech[0], thred=0.03),
            'style': style[0].cpu().numpy(),
        }
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in values.items()}, speech.shape[-1]


def cache_clip(path, dest, session, spec):
    waveform = read_at(path, SAMPLE_RATE).mean(axis=1)
    if np.mean(waveform**2) < 1e-10:
        raise ValueError(f'Silent audio after downmix: {path}')
    values, samples = extract(session, waveform)
    validate_features(path, values, len(waveform), samples)
    wav_sha = digest(waveform.tobytes())
    np.savez(
        dest,
        **values,
        clip_id=dest.stem,
        wav_sha256=wav_sha,
        spec_sha256=spec,
        samples_16k=samples,
        samples_44100=len(waveform),
    )
    return {
        'id': dest.stem,
        'source': 'original',
        'split': 'train',
        'sample_rate': SAMPLE_RATE,
        'frames': len(waveform),
        'mel_frames': values['mel'].shape[1],
        'wav_sha256': wav_sha,
        'feature_sha256': sha256(dest),
        'feature_spec_sha256': spec,
    }


def prepare(source, output, device):
    from ..backends.yingmusic_svc import YingMusicSession

    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or (output.exists() and any(output.iterdir())):
        raise ValueError('Choose an empty output directory outside the source folder')
    paths = clips(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        session = YingMusicSession(paths[0], work, device=device)
        spec = {
            'yingmusic': session.info['upstream_commit'],
            'mel': session.bundle[-1],
            'storage_dtype': 'float32',
        }
        spec['spec_sha256'] = identity(spec)
        data = work / 'dataset'
        features = data / '02_features'
        features.mkdir(parents=True)
        manifest = data / '00_manifest'
        write_json(manifest / 'feature_spec.json', spec)
        with (manifest / 'train.jsonl').open('w', encoding='utf-8') as stream:
            for i, path in enumerate(paths, 1):
                print(f'[{i}/{len(paths)}] {path.name}', flush=True)
                dest = features / f'{i:06d}.npz'
                row = cache_clip(path, dest, session, spec['spec_sha256'])
                row['feature_path'] = dest.relative_to(data).as_posix()
                row['source_path'] = path.relative_to(source).as_posix()
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        dataset = FeatureDataset(data)
        data.replace(output)
    print(f'Prepared {len(dataset)} clips in {output}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Directory of clean single-speaker clips')
    parser.add_argument('--output', type=Path, required=True, help='New or empty dataset directory')
    parser.add_argument('--device', default='cuda', help='CUDA device, e.g. cuda:0')
    args = parser.parse_args(argv)
    prepare(args.input, args.output, args.device)
