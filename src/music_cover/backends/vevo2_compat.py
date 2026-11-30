"""Process-local Vevo2 compatibility; no edits to site-packages or Amphion.

Only unused WORLD/F0 imports are made lazy. Official FM, tokenizer, Mel,
Whisper features, attention and vocoder mathematics remain upstream code.
"""
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
from ..audio import sha256
from ..common.paths import ROOT
from ..vevo2 import assets, RUNTIME


def check_runtime(root=ROOT):
    root = Path(root)
    runtime = root / RUNTIME
    manifest = runtime / 'runtime_manifest.json'
    if not manifest.is_file():
        raise FileNotFoundError('Run scripts/setup/download_vevo2.py to prepare scoped dependencies')
    record = json.loads(manifest.read_text())
    if record['packages'] != assets(root)['runtime_packages']:
        raise ValueError('Vevo2 dependency installation does not match its lock')
    for name, digest in record['files'].items():
        p = runtime / name
        if not p.is_file() or sha256(p) != digest:
            raise ValueError(f'Vevo2 runtime file changed: {p}')
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    importlib.invalidate_caches()
    for package in record['packages']:
        if importlib.metadata.version(package['name']) != package['version']:
            raise ValueError('Wrong Vevo2 optional dependency version')
    return record


def patched_module(name, path, replacements, values=None):
    """Exact replacement counts make pinned upstream changes fail closed."""
    if name in sys.modules:
        raise RuntimeError(f'Vevo2 module was imported before scoped patching: {name}')
    source = Path(path).read_text()
    for old, new, count in replacements:
        if source.count(old) != count:
            raise ValueError(f'Unexpected upstream source for {name}: {old}')
        source = source.replace(old, new)
    parent = name.rpartition('.')[0]
    if parent:
        importlib.import_module(parent)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(values or {})
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), 'exec'), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_modules(root=ROOT):
    root = Path(root)
    check_runtime(root)
    source = root / 'third_party/Amphion'
    sys.path.insert(0, str(source))
    patched_module('models.codec.melvqgan.melspec', source / 'models/codec/melvqgan/melspec.py',
                   [('import pyworld as pw\n', '', 1)])
    llama = patched_module('models.vc.flow_matching_transformer.llama_nar',
        source / 'models/vc/flow_matching_transformer/llama_nar.py',
        [('if self.config.pretraining_tp > 1:', "if getattr(self.config, 'pretraining_tp', 1) > 1:", 2)])
    lazy_f0 = ('def extract_f0_hz(*args, **kwargs):\n'
               '    from evaluation.metrics.f0.f0_corr import extract_f0_hz as implementation\n'
               '    return implementation(*args, **kwargs)\n')
    module = patched_module('models.svc.vevo2.vevo2_utils', source / 'models/svc/vevo2/vevo2_utils.py',
        [('from evaluation.metrics.f0.f0_corr import extract_f0_hz\n', lazy_f0, 1),
         ('whisper.load_model("medium", self.device)', 'whisper.load_model(str(whisper_checkpoint), self.device)', 1)],
        {'whisper_checkpoint': root / 'models/Whisper-medium/medium.pt'})
    return module, llama


def strict_loader(audit):
    """Load every inference tensor exactly; audit unused tokenizer decoder keys."""
    import torch
    from safetensors.torch import load_file

    def load(build, cfg, checkpoint, device):
        model = build(cfg, torch.device('cpu'))
        path = Path(checkpoint) / 'model.safetensors'
        state = load_file(str(path), device='cpu')
        expected = model.state_dict()
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        allowed = ('decoder.', 'whisper_output_layer.', 'chromagram_output_layer.') if build.__name__ == 'build_coco_model' else ()
        if missing or any(not k.startswith(allowed) for k in extra):
            raise ValueError(f'Vevo2 checkpoint coverage: missing={missing}, unexpected={extra}')
        used = {k: state[k] for k in expected}
        model.load_state_dict(used, strict=True)
        for k, tensor in model.state_dict().items():
            if not torch.equal(tensor, state[k]):
                raise ValueError(f'Vevo2 tensor differs from checkpoint: {k}')
        if hasattr(model, 'diff_estimator'):
            model.diff_estimator.config.use_cache = False
        audit.append({'builder': build.__name__, 'checkpoint': str(path),
                      'strict_inference_state_load': True, 'state_tensors': len(expected),
                      'parameter_count': sum(p.numel() for p in model.parameters()),
                      'unused_training_decoder_keys': extra, 'all_loaded_tensors_equal': True})
        del state, used
        return model.eval().requires_grad_(False).to(device)
    return load


def preflight():
    load_modules()
    print('Vevo2 scoped runtime imports OK')
