"""YingMusic-SVC attention adapters and their two inference formats."""

import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F

_PROJECTIONS = ('wqkv', 'wo')
_FORMAT = 'yingmusic-lora-v1'


class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.rank = rank
        self.alpha = alpha
        self.lora_A = nn.Parameter(self.weight.new_empty(rank, linear.in_features))
        self.lora_B = nn.Parameter(self.weight.new_zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return F.linear(x, self.weight, self.bias) + update * (self.alpha / self.rank)


def validate_state(state, expected):
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError('Expected YingMusic cfm and length_regulator')
    for name, tensors in expected.items():
        validate_tensors(state[name], tensors)


def validate_tensors(state, expected):
    mismatch = set(state) ^ set(expected)
    if mismatch:
        raise ValueError(f'YingMusic weight keys mismatch: {sorted(mismatch)[:10]}')
    for key, target in expected.items():
        value = state[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != target.shape
            or value.dtype != target.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f'Invalid YingMusic tensor: {key}')


def configure(networks, base_path, rank=8, alpha=16):
    """Install the verified base, freeze it, then attach trainable A/B matrices."""
    state = torch.load(base_path, map_location='cpu', weights_only=True)['net']
    validate_state(state, {k: module.state_dict() for k, module in networks.named_children()})
    for name, module in networks.named_children():
        module.load_state_dict(state[name], strict=True)
    networks.requires_grad_(False)
    for layer in networks.cfm.estimator.transformer.layers:
        for key in _PROJECTIONS:
            linear = getattr(layer.attention, key)
            if rank > min(linear.weight.shape):
                raise ValueError(f'LoRA rank exceeds attention.{key} dimensions')
            setattr(layer.attention, key, LoRALinear(linear, rank, alpha))
    targets = [name for name, layer in networks.named_modules() if isinstance(layer, LoRALinear)]
    return {
        'parameters': sum(p.numel() for p in networks.parameters()),
        'trainable': sum(p.numel() for p in networks.parameters() if p.requires_grad),
        'targets': targets,
        'rank': rank,
        'alpha': alpha,
    }


@torch.no_grad()
def merge_adapter(base, payload, base_sha256):
    """Apply an adapter once to the immutable CPU base, also used by export."""
    meta = payload['metadata']
    if meta['format'] != _FORMAT or meta['base_sha256'] != base_sha256:
        raise ValueError('YingMusic adapter requires the matching official checkpoint')
    rank, alpha = meta['rank'], meta['alpha']
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid YingMusic LoRA rank or alpha')
    cfm = dict(base['cfm'])
    suffixes = tuple(f'.attention.{key}.weight' for key in _PROJECTIONS)
    targets = {'cfm.' + key.removesuffix('.weight') for key in cfm if key.endswith(suffixes)}
    adapter = payload['adapter']
    if (
        not targets
        or set(meta['targets']) != targets
        or len(meta['targets']) != len(targets)
        or set(adapter) != {f'{name}.lora_{s}' for name in targets for s in 'AB'}
    ):
        raise ValueError('YingMusic adapter targets do not match the base DiT')
    for name in targets:
        key = name.removeprefix('cfm.') + '.weight'
        weight = cfm[key]
        a, b = adapter[name + '.lora_A'], adapter[name + '.lora_B']
        if (
            rank > min(weight.shape)
            or a.shape != (rank, weight.size(1))
            or b.shape != (weight.size(0), rank)
            or a.dtype != weight.dtype
            or b.dtype != weight.dtype
        ):
            raise ValueError(f'Incompatible LoRA projection: {key}')
        cfm[key] = torch.addmm(weight, b, a, alpha=alpha / rank)
        if not torch.isfinite(cfm[key]).all():
            raise ValueError(f'Non-finite LoRA projection: {key}')
    return dict(base, cfm=cfm)


def atomic_save(payload, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def adapter_parameters(networks):
    return {k: p for k, p in networks.named_parameters() if k.endswith(('.lora_A', '.lora_B'))}


@torch.no_grad()
def export_weights(networks, output_dir, base_sha256, step):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = {k: v for k, v in networks.named_modules() if isinstance(v, LoRALinear)}
    first = next(iter(targets.values()))
    metadata = {
        'format': _FORMAT,
        'base_sha256': base_sha256,
        'targets': list(targets),
        'rank': first.rank,
        'alpha': first.alpha,
    }
    adapter = {k: v.detach().cpu() for k, v in adapter_parameters(networks).items()}
    payload = {'metadata': metadata, 'adapter': adapter, 'step': step}
    base = {k: {} for k in ('cfm', 'length_regulator')}
    for key, value in networks.state_dict().items():
        if key in adapter or key == 'cfm._inv_sigma_running':
            continue
        component, name = key.split('.', 1)
        base[component][name] = value.cpu()
    merged = merge_adapter(base, payload, base_sha256)
    atomic_save(payload, out / 'adapter.pt')
    atomic_save({'net': merged, 'step': step, 'mode': 'lora', 'base_sha256': base_sha256}, out / 'model.pt')
    return {'model': str(out / 'model.pt'), 'adapter': str(out / 'adapter.pt')}
