"""Single-GPU or torchrun training of YingMusic-SVC attention LoRA."""

import json
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict

import numpy as np

from ..common.io import write_json
from ..common.paths import ROOT
from ..yingmusic import CHECKPOINT, CONFIG, check_assets
from .config import parse
from .dataset import CONTEXT_FRAMES, FeatureDataset, collate_pairs
from .sampling import batches


def resume_contract(cfg, dataset, world, base_sha):
    settings = asdict(cfg)
    for key in ('steps', 'save_every', 'workers'):
        settings.pop(key)
    return {
        'version': 1,
        'settings': settings,
        'dataset': dataset.fingerprint,
        'world_size': world,
        'base_sha256': base_sha,
    }


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def truncate_metrics(path, step):
    """An interrupted run may have logged updates beyond its last checkpoint."""
    if not path.exists():
        return
    with path.open('r+b') as log:
        for line in log:
            if json.loads(line)['step'] == step:
                log.truncate(log.tell())
                break


def run(args, cfg, dataset, device, rank, world):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader

    from . import checkpoint, weights
    from .model import build_networks

    if cfg.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use --precision fp32 on GPUs without BF16 support')
    lock = check_assets()
    base_sha = next(a['sha256'] for a in lock['assets'] if a['path'] == CHECKPOINT)
    project = ROOT / lock['source']['path']
    sys.path.insert(0, str(project))
    seed_all(cfg.seed)
    net = build_networks(project, ROOT / CONFIG)
    audit = weights.configure(net, ROOT / CHECKPOINT, cfg.rank, cfg.alpha)
    net.to(device)
    net.setup(cfg.batch_size, CONTEXT_FRAMES)
    trainable = list(weights.adapter_parameters(net).values())
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    output = args.output
    contract = resume_contract(cfg, dataset, world, base_sha)
    seed_all(cfg.seed + rank)
    start = checkpoint.restore(output, net, optimizer, contract, rank) if args.resume else 0
    if start >= cfg.steps:
        raise ValueError(f'Already at step {start}. Increase --steps to continue')
    effective_batch = cfg.batch_size * cfg.accumulation * world
    metrics = output / 'metrics.jsonl'
    if rank == 0:
        if args.resume:
            truncate_metrics(metrics, start)
        report = {
            'contract': contract,
            'model': audit,
            'settings': asdict(cfg),
            'start_step': start,
            'effective_batch': effective_batch,
            'dataset': str(dataset.root),
            'clips': len(dataset),
            'device': torch.cuda.get_device_name(device),
            'torch': str(torch.__version__),
        }
        write_json(output / 'run.json', report)
        print(
            f'LoRA: {audit["trainable"]:,} trainable, {len(dataset)} clips, '
            f'global batch {effective_batch}, updates {start + 1}..{cfg.steps}',
            flush=True,
        )
    model = net
    if world > 1:
        model = DistributedDataParallel(net, device_ids=[device.index], broadcast_buffers=False)
    loader = DataLoader(
        dataset,
        batch_sampler=batches(len(dataset), cfg, start, rank, world),
        num_workers=cfg.workers,
        collate_fn=collate_pairs,
        pin_memory=True,
        multiprocessing_context='spawn' if cfg.workers else None,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    stream = iter(loader)

    def transfer(clip):
        return {k: v.to(device, non_blocking=True) for k, v in clip.items() if torch.is_tensor(v)}

    for step in range(start + 1, cfg.steps + 1):
        tick = time.monotonic()
        lr = cfg.learning_rate * min(1.0, step / max(1, cfg.warmup))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        value = torch.zeros((), device=device)
        for micro in range(cfg.accumulation):
            batch = [(transfer(ref), transfer(tgt)) for ref, tgt in next(stream)]
            sync = world == 1 or micro == cfg.accumulation - 1
            with nullcontext() if sync else model.no_sync():
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg.precision == 'bf16'):
                    loss = model(batch) / cfg.accumulation
                loss.backward()
                value += loss.detach()
        if world > 1:
            dist.all_reduce(value)
            value /= world
        if not torch.isfinite(value):
            raise FloatingPointError(f'Invalid loss at update {step}')
        norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.clip_grad, error_if_nonfinite=True)
        optimizer.step()
        if rank == 0:
            row = {
                'step': step,
                'loss': value.item(),
                'grad_norm': norm.item(),
                'lr': lr,
                'samples': effective_batch * step,
                'elapsed_s': round(time.monotonic() - tick, 4),
            }
            line = json.dumps(row, allow_nan=False)
            with metrics.open('a') as log:
                log.write(line + '\n')
            if step == start + 1 or step % 10 == 0 or step == cfg.steps:
                print(line, flush=True)
        if step % cfg.save_every == 0 or step == cfg.steps:
            checkpoint.save(output, net, optimizer, contract, step, rank)


def main(argv=None):
    args, cfg = parse(argv)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    data = FeatureDataset(args.dataset, seed=cfg.seed)
    if args.plan:
        if rank == 0:
            print(
                json.dumps(
                    {
                        'settings': asdict(cfg),
                        'targets': len(data),
                        'manifest': data.fingerprint,
                        'effective_batch': world * cfg.batch_size * cfg.accumulation,
                        'output': str(args.output),
                    },
                    indent=2,
                )
            )
        return
    if args.resume and not (args.output / 'resume.pt').is_file():
        raise FileNotFoundError(args.output / 'resume.pt')
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Output is not empty. Choose a new run or use --resume')
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError('Training requires CUDA. Use --plan for a CPU manifest check.')
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl', device_id=device)
    try:
        run(args, cfg, data, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
