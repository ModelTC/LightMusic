"""Read YingMusic features at their native frame rates and pair clips for LoRA."""

import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np

from ..common.io import identity
from ..yingmusic import assets

SAMPLE_RATE = 44100
HOP = 512
# Match the pinned inference window, including its integer division.
CONTEXT_FRAMES = (SAMPLE_RATE // HOP) * 30


def collate_pairs(items):
    """The length regulator aligns each clip before padding the batch."""
    return items


def digest(data):
    return hashlib.sha256(data).hexdigest()


def feature_spec(path):
    spec = json.loads(path.read_bytes())
    fingerprint = spec.pop('spec_sha256')
    if identity(spec) != fingerprint:
        raise ValueError('Feature specification checksum mismatch')
    mel = spec['mel']
    if (
        spec['yingmusic'] != assets()['source']['revision']
        or spec['storage_dtype'] != 'float32'
        or (mel['sampling_rate'], mel['num_mels'], mel['hop_size']) != (SAMPLE_RATE, 128, HOP)
    ):
        raise ValueError('Incompatible YingMusic feature specification')
    return fingerprint


def validate_features(name, values, frames, samples_16k):
    if abs(samples_16k - frames * 16000 / SAMPLE_RATE) > 1:
        raise ValueError(f'Invalid resampled length for {name}')
    shapes = {
        'mel': (128, frames // HOP),
        'whisper': (samples_16k // 320 + 1, 768),
        'style': (192,),
        'f0': (samples_16k // 160 + 1,),
    }
    for key, shape in shapes.items():
        array = values[key]
        if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f'Invalid {key} for {name}')
    f0 = values['f0']
    if not np.any((f0 >= 50) & (f0 <= 1100)):
        raise ValueError(f'No voiced frames for {name}')


class FeatureDataset:
    """All clips are targets. Prefer a distinct 6–10 second recording as prompt."""

    def __init__(self, root: Path, seed: int = 42):
        self.root = Path(root).resolve()
        self.seed = seed
        manifest = self.root / '00_manifest'
        spec = feature_spec(manifest / 'feature_spec.json')
        raw = (manifest / 'train.jsonl').read_bytes()
        self.fingerprint = digest(raw)
        self.rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(self.rows) < 2 or len({row.get('speaker_id') for row in self.rows}) != 1:
            raise ValueError('Provide at least two clips from one speaker')
        for key in ('id', 'feature_path', 'wav_sha256'):
            if len({row[key] for row in self.rows}) != len(self.rows):
                raise ValueError(f'Duplicate {key} in training manifest')

        self.texts = []
        self.preferred, self.others = [], []
        for i, row in enumerate(self.rows):
            if (
                row['split'] != 'train'
                or row['sample_rate'] != SAMPLE_RATE
                or row['feature_spec_sha256'] != spec
                or row['mel_frames'] != row['frames'] // HOP
                or not SAMPLE_RATE <= row['frames'] <= 25 * SAMPLE_RATE
            ):
                raise ValueError(f'Invalid training metadata for {row["id"]}')
            self.texts.append(''.join(c for c in row.get('text', '').casefold() if c.isalnum()))
            if row['source'] == 'original':
                pool = self.preferred if 6 * SAMPLE_RATE <= row['frames'] <= 10 * SAMPLE_RATE else self.others
                pool.append(i)
        for i, row in enumerate(self.rows):
            if next(self._eligible(i), None) is None:
                raise ValueError(f'No distinct prompt fits the YingMusic context for {row["id"]}')

    def _eligible(self, index):
        remaining = CONTEXT_FRAMES - self.rows[index]['mel_frames']
        for pool in (self.preferred, self.others):
            found = False
            for j in pool:
                if (
                    j != index
                    and self.rows[j]['mel_frames'] < remaining
                    and (not self.texts[index] or self.texts[index] != self.texts[j])
                ):
                    yield j
                    found = True
            if found:
                break

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        epoch, index = key if isinstance(key, tuple) else (0, key)
        choices = list(self._eligible(index))
        start = random.Random(f'{self.seed}:{self.rows[index]["id"]}').randrange(len(choices))
        return self._load(choices[(start + epoch) % len(choices)]), self._load(index)

    def _load(self, index):
        import torch

        row = self.rows[index]
        name = row['id']
        path = (self.root / row['feature_path']).resolve()
        if not path.is_relative_to(self.root) or path.suffix != '.npz':
            raise ValueError(f'Invalid feature path for {name}')
        raw = path.read_bytes()
        if digest(raw) != row['feature_sha256']:
            raise ValueError(f'Feature checksum mismatch for {name}')
        with np.load(io.BytesIO(raw), allow_pickle=False) as bundle:
            if (
                bundle['clip_id'].item() != name
                or bundle['wav_sha256'].item() != row['wav_sha256']
                or bundle['spec_sha256'].item() != row['feature_spec_sha256']
                or bundle['samples_44100'].item() != row['frames']
            ):
                raise ValueError(f'Feature metadata mismatch for {name}')
            values = {k: bundle[k] for k in ('mel', 'whisper', 'style', 'f0')}
            validate_features(name, values, row['frames'], bundle['samples_16k'].item())
        # Keep raw RMVPE estimates in the cache. Mask out-of-band pitches in memory.
        f0 = values['f0']
        f0[(f0 < 50) | (f0 > 1100)] = 0
        return {'id': name, **{k: torch.from_numpy(v) for k, v in values.items()}}
