"""Checkpoint trainable weights, frequency statistics and per-rank random streams."""

import random

import numpy as np
import torch
import torch.distributed as dist

from ..common.io import write_json
from .weights import adapter_parameters, atomic_save, export_weights, validate_tensors


def random_state():
    name, keys, pos, gaussian, cache = np.random.get_state()
    return {
        'python': random.getstate(),
        'numpy': (name, keys.tolist(), pos, gaussian, cache),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state(),
    }


def set_random_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


def save(output, net, optimizer, contract, step, rank):
    rng = [random_state()]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, rng[0])
        rng = states
    if rank == 0:
        directory = output / 'exports' / f'step_{step:06d}'
        files = export_weights(net, directory, contract['base_sha256'], step)
        adapter = {key: p.detach() for key, p in adapter_parameters(net).items()}
        atomic_save(
            {
                'contract': contract,
                'step': step,
                'adapter': adapter,
                'ema': net.cfm._inv_sigma_running,
                'optimizer': optimizer.state_dict(),
                'rng': rng,
            },
            output / 'resume.pt',
        )
        write_json(output / 'latest.json', {'step': step, 'files': files})
    if dist.is_initialized():
        dist.barrier()


@torch.no_grad()
def restore(output, net, optimizer, contract, rank):
    state = torch.load(output / 'resume.pt', map_location='cpu', weights_only=True)
    if state['contract'] != contract:
        raise ValueError('Resume requires the same dataset, training settings, world size and base')
    params = adapter_parameters(net)
    validate_tensors(state['adapter'], params)
    for key, param in params.items():
        param.copy_(state['adapter'][key])
    # The pinned CFM registers this buffer lazily on the first batch.
    device = next(net.parameters()).device
    net.cfm.register_buffer('_inv_sigma_running', state['ema'].to(device))
    optimizer.load_state_dict(state['optimizer'])
    set_random_state(state['rng'][rank])
    return state['step']
