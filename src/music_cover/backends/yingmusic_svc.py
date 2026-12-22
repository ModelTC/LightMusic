"""Run pinned YingMusic-SVC and LoRA exports in a dedicated process."""

import argparse
import importlib.metadata
import os
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..audio import sha256
from ..common.io import write_json
from ..common.macos import vendor_root
from ..common.paths import ROOT
from ..common.voice_paths import portable_path
from ..runtime import allocator_record, inference_device, reset_cuda_peak, synchronize
from ..voice import voice_record
from ..yingmusic import (
    CHECKPOINT,
    OFFICIAL_STEPS,
    check_assets,
    resolve_voice,
    validate_audio,
    validate_output,
)


def _seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _install(model, state, *, verify_only=False):
    """Check both submodules and persistent buffers before replacing any weights."""
    import torch

    from ..yingmusic_training.weights import validate_state

    validate_state(state, {key: module.state_dict() for key, module in model.items()})
    audit = {}
    for key, module in model.items():
        if not verify_only:
            module.load_state_dict(state[key], strict=True)
        module.eval()
        for name, tensor in module.state_dict().items():
            if not torch.equal(tensor.detach().cpu(), state[key][name]):
                raise ValueError(f'YingMusic-SVC loaded tensor differs from checkpoint: {key}.{name}')
        audit[key] = {
            'parameters': len(list(module.parameters())),
            'all_parameters_exactly_matched': True,
            'checkpoint_extra_keys': [],
        }
    return audit


class YingMusicSession:
    """Reuse the frozen encoders and vocoder across sequential conversions."""

    def __init__(self, reference, work_dir, device='cuda', seed=42):
        self.reference = Path(reference).resolve()
        out = Path(work_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        voice = resolve_voice('zero_shot', None)
        lock = check_assets()
        self.base_sha = next(a['sha256'] for a in lock['assets'] if a['path'] == CHECKPOINT)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        project = vendor_root(ROOT, device) / lock['source']['path']
        # Seed-VC imports another top-level "modules" package.
        for key in ('my_inference', 'modules.commons'):
            module = sys.modules.get(key)
            if module and not Path(module.__file__).resolve().is_relative_to(project.resolve()):
                raise ImportError('Run YingMusic in a dedicated process, apart from Seed-VC')
        sys.path.insert(0, str(project))
        import my_inference as upstream
        import torch
        from huggingface_hub import constants

        from .seed_vc_runtime import configure_bigvgan_loader

        os.environ['HF_HUB_CACHE'] = str(ROOT / 'cache/huggingface/hub')
        constants.HF_HUB_CACHE = os.environ['HF_HUB_CACHE']
        configure_bigvgan_loader()
        self.upstream = upstream
        self.device = inference_device(device)
        self.seed = seed
        _seed(seed)
        assets = {(a['repo_id'], a['filename']): ROOT / a['path'] for a in lock['assets']}

        def local_asset(repo_id, model_filename='pytorch_model.bin', config_filename=None):
            if config_filename is not None or (repo_id, model_filename) not in assets:
                raise ValueError(f'Unregistered YingMusic-SVC asset: {repo_id}/{model_filename}')
            return str(assets[repo_id, model_filename])

        config = yaml.safe_load(voice['config'].read_text())
        config['model_params']['vocoder']['name'] = str(ROOT / 'models/BigVGAN')
        config['model_params']['speech_tokenizer']['name'] = str(ROOT / 'models/Whisper-small')
        runtime_config = out / 'runtime_model_config.yml'
        runtime_config.write_text(yaml.safe_dump(config, sort_keys=False))
        self.options = argparse.Namespace(
            target=str(self.reference),
            expname='native',
            uuid='yingmusic',
            checkpoint=str(voice['checkpoint']),
            config=str(runtime_config),
            diffusion_steps=OFFICIAL_STEPS,
            length_adjust=1.0,
            inference_cfg_rate=0.7,
            f0_condition=True,
            semi_tone_shift=0,
            fp16=True,
        )
        reset_cuda_peak(self.device)
        started = time.monotonic()
        original = upstream.load_custom_model_from_hf
        upstream.load_custom_model_from_hf = local_asset
        try:
            self.bundle = upstream.load_models_api(self.options, device=self.device)
        finally:
            upstream.load_custom_model_from_hf = original
        self.base = torch.load(voice['checkpoint'], map_location='cpu', weights_only=True)['net']
        audit = _install(self.bundle[0], self.base, verify_only=True)
        synchronize(self.device)
        self.official = dict(voice_record(voice), step=0, weight_load=audit, base_sha256=self.base_sha)
        self.selected = self.official
        self.info = {
            'python': sys.executable,
            'prefix': sys.prefix,
            'upstream_commit': lock['source']['revision'],
            'assets': lock['assets'],
            'runtime_model_config_sha256': sha256(runtime_config),
            'packages': {
                p: importlib.metadata.version(p)
                for p in ('torch', 'torchaudio', 'transformers', 'numpy', 'librosa', 'huggingface-hub')
            },
            'load_seconds': time.monotonic() - started,
        }

    def select(self, path=None):
        """Load either LoRA export against the original base, or restore zero-shot."""
        import torch

        from ..yingmusic_training.weights import merge_adapter

        if path is None:
            if self.selected is not self.official:
                _install(self.bundle[0], self.base)
                self.selected = self.official
            return self.selected
        self.selected = None
        path = Path(path).resolve()
        payload = torch.load(path, map_location='cpu', weights_only=True)
        step = payload.get('step')
        if type(step) is not int or step < 1:
            raise ValueError(f'Invalid training step in {path}')
        record = dict(self.official, mode='lora', step=step)
        if 'adapter' in payload and 'metadata' in payload:
            state = merge_adapter(self.base, payload, self.base_sha)
            key = 'adapter'
        elif payload.get('mode') == 'lora' and 'net' in payload:
            if payload['base_sha256'] != self.base_sha:
                raise ValueError(f'Incorrect base checkpoint for {path}')
            state = payload['net']
            key = 'checkpoint'
        else:
            raise ValueError(f'Expected a YingMusic LoRA adapter.pt or model.pt export: {path}')
        record[key] = {'path': portable_path(path), 'sha256': sha256(path)}
        record['weight_load'] = _install(self.bundle[0], state)
        self.selected = record
        return record

    def convert(self, source, output):
        if self.selected is None:
            raise ValueError('Select valid weights before conversion')
        source, output = Path(source).resolve(), Path(output).resolve()
        if output in (source, self.reference) or output.suffix.lower() != '.wav':
            raise ValueError('Use a separate WAV output')
        src, ref = validate_audio(source, self.reference)
        output.parent.mkdir(parents=True, exist_ok=True)
        chunks = []
        cfm = self.bundle[0].cfm
        inference = cfm.inference

        def audited_inference(*values, **kwargs):
            chunks.append(
                {
                    'condition_frames': int(values[0].shape[1]),
                    'prompt_frames': int(values[2].shape[-1]),
                    'steps': int(values[5]),
                }
            )
            return inference(*values, **kwargs)

        _seed(self.seed)
        started = time.monotonic()
        with TemporaryDirectory(dir=output.parent) as tmp:
            options = argparse.Namespace(**vars(self.options), source=str(source), output=tmp)
            cfm.inference = audited_inference
            try:
                wav = Path(self.upstream.run_inference(options, self.bundle, device=self.device))
            finally:
                cfm.inference = inference
            synchronize(self.device)
            elapsed = time.monotonic() - started
            info = validate_output(src, wav)
            wav.replace(output)
        return {
            **self.info,
            **self.selected,
            'source_sha256': src['sha256'],
            'reference_sha256': ref['sha256'],
            'source': src,
            'reference': ref,
            'output': info,
            'effective_reference_frames': ref['frames'],
            'reference_truncated': False,
            'steps': OFFICIAL_STEPS,
            'seed': self.seed,
            'semitones': 0,
            'auto_f0_adjust': False,
            'length_adjust': 1.0,
            'inference_cfg_rate': 0.7,
            'f0_condition': True,
            'fp16': True,
            'training_performed': False,
            'reference_required': True,
            'dry_output': True,
            'inference_seconds': elapsed,
            'rtf': elapsed / src['duration_s'],
            **allocator_record(self.device),
            'chunks': chunks,
        }


def convert(args):
    if args.steps != OFFICIAL_STEPS:
        raise ValueError('YingMusic-SVC uses the official 100-step inference preset')
    voice = resolve_voice(args.voice_mode, args.voice_profile)
    out = Path(args.output).resolve()
    session = YingMusicSession(args.reference, out, args.device, args.seed)
    session.select(voice.get('profile'))
    write_json(out / 'conversion.json', session.convert(args.input, out / 'converted.wav'))
