"""YingMusic LoRA settings shared by the CLI and resume checks."""

import argparse
import math
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from ..common.paths import ROOT


@dataclass(frozen=True)
class Settings:
    rank: int
    alpha: float
    learning_rate: float
    steps: int
    save_every: int
    batch_size: int
    accumulation: int
    precision: str
    seed: int
    workers: int
    warmup: int
    weight_decay: float
    clip_grad: float

    def __post_init__(self):
        if self.precision not in ('bf16', 'fp32'):
            raise ValueError('Choose bf16 or fp32 precision')
        for field in fields(self):
            if field.name == 'precision':
                continue
            value = getattr(self, field.name)
            allowed = (int,) if field.type is int else (int, float)
            zero_ok = field.name in ('seed', 'workers', 'warmup', 'weight_decay')
            if type(value) not in allowed or not math.isfinite(value) or value < 0 or (value == 0 and not zero_ok):
                raise ValueError(f'Invalid {field.name}={value!r}')


def parse(argv=None):
    parser = argparse.ArgumentParser(description='Train YingMusic-SVC attention LoRA')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/yingmusic_train/lora.yaml')
    parser.add_argument('--dataset', type=Path, required=True, help='Prepared feature directory')
    parser.add_argument('--output', type=Path, required=True, help='Separate training run directory')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--resume', action='store_true', help='Continue from resume.pt in --output')
    action.add_argument('--plan', action='store_true', help='Check settings and manifest without CUDA or writes')
    for field in fields(Settings):
        parser.add_argument('--' + field.name.replace('_', '-'), type=field.type)
    args = parser.parse_args(argv)
    raw = yaml.safe_load(args.config.read_text())
    names = {f.name for f in fields(Settings)}
    if not isinstance(raw, dict) or set(raw) != names:
        parser.error('Expected exactly the settings in configs/yingmusic_train/lora.yaml')
    raw.update({k: v for k, v in vars(args).items() if k in names and v is not None})
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    if args.dataset.is_relative_to(args.output) or args.output.is_relative_to(args.dataset):
        parser.error('Choose separate dataset and training run directories')
    return args, Settings(**raw)
