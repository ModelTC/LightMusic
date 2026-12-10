from __future__ import annotations
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from ..common.paths import ROOT
from ..common.macos import vendor_root
from ..common.io import write_json
from ..audio import sha256
from ..voice import resolve_voice, voice_record
from ..voice_weights import check_parameter_coverage
from ..common.voice_paths import runtime_model_config

def convert(args):
    if args.device == 'mps' and (args.voice_mode != 'zero_shot' or args.checkpoint or args.lora_adapter):
        raise ValueError('Seed-VC on MPS supports the zero_shot base model')
    voice = resolve_voice(getattr(args, 'voice_mode', 'zero_shot'), getattr(args, 'voice_profile', None))
    adapter_arg = getattr(args, 'lora_adapter', None)
    if adapter_arg and (not getattr(args, 'checkpoint', None) or not getattr(args, 'model_config', None) or getattr(args, 'voice_profile', None)):
        raise ValueError('Validation adapter requires explicit base/config and no published profile')
    if getattr(args, 'checkpoint', None) and (not getattr(args, 'model_config', None) or getattr(args, 'voice_profile', None)):
        raise ValueError('Validation checkpoint requires config and no published profile')
    # Candidate checkpoints are accepted only by the isolated validation controller.
    if getattr(args, 'checkpoint', None):
        voice = {**voice, 'mode': 'candidate', 'checkpoint': Path(args.checkpoint).resolve(),
                 'config': Path(args.model_config).resolve()}
    if adapter_arg:
        voice.update(mode='lora_candidate', adapter=Path(adapter_arg).resolve())
    if voice.get('mode') == 'lora':
        from ..lora import check_reference
        check_reference(args.reference, voice['reference'])
    # Keep upstream relative asset lookup intact. All changes stay inside this project.
    project = vendor_root(ROOT, args.device) / "third_party/seed-vc"
    os.chdir(project)
    sys.path.insert(0, str(project))
    import inference
    from .seed_vc_runtime import configure_bigvgan_loader
    configure_bigvgan_loader()
    import torch
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device is not None:
        inference.device = torch.device(args.device)
    if args.device != "mps":
        torch.cuda.manual_seed_all(args.seed)
    local_auxiliary = {
        ("lj1995/VoiceConversionWebUI", "rmvpe.pt"): ROOT / "models/RMVPE/rmvpe.pt",
        ("funasr/campplus", "campplus_cn_common.bin"): ROOT / "models/CAMPPlus/campplus_cn_common.bin",
    }
    def local_asset(repo_id, model_filename="pytorch_model.bin", config_filename=None):
        if config_filename is not None or (repo_id, model_filename) not in local_auxiliary:
            raise ValueError(f"Unregistered voice model asset: {repo_id}/{model_filename}")
        return str(local_auxiliary[repo_id, model_filename])
    inference.load_custom_model_from_hf = local_asset
    original_loader = inference.load_checkpoint
    def checked_loader(model, optimizer, path, **kwargs):
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload.get('adaptation_scope') not in (None, 'speaker'):
            raise ValueError('Only speaker-level checkpoints are supported')
        state = payload['net']
        check_parameter_coverage(model, state)
        del state, payload
        return original_loader(model, optimizer, path, **kwargs)
    inference.load_checkpoint = checked_loader
    runtime_config = runtime_model_config(voice['config'], Path(args.output) / 'runtime_model_config.yml')
    adapter_audit = None
    hooks, calls = [], {}
    if 'adapter' in voice:
        from ..lora import checked_adapter
        from modules import lora as native_lora
        payload = checked_adapter(voice['adapter'], sha256(voice['checkpoint']))
        if voice.get('adapter_metadata') is not None and payload['metadata'] != voice['adapter_metadata']:
            raise ValueError('Published adapter metadata differs from the actual file')
        original_attach = native_lora.attach_adapter
        def audited_attach(models, config, base_hash, filename):
            nonlocal adapter_audit
            metadata = original_attach(models, config, base_hash, filename)
            actual = native_lora.adapter_parameters(models)
            if set(actual) != set(payload['adapter']) or not all(
                    torch.equal(value.detach().cpu(), payload['adapter'][name]) for name, value in actual.items()):
                raise ValueError('Actual loaded LoRA tensors differ from the requested adapter')
            for name, layer in models['cfm'].named_modules():
                if isinstance(layer, native_lora.LoRALinear):
                    calls[name] = 0
                    def counted(module, inputs, output, key=name): calls[key] += 1
                    hooks.append(layer.register_forward_hook(counted))
            adapter_audit = {'adapter_sha256': sha256(filename), 'base_sha256': base_hash,
                'metadata': metadata, 'loaded_tensors': len(actual), 'all_tensors_exactly_matched': True}
            return metadata
        native_lora.attach_adapter = audited_attach
    options = argparse.Namespace(
        source=args.input, target=args.reference, output=args.output,
        diffusion_steps=args.steps, length_adjust=1.0, inference_cfg_rate=0.7,
        f0_condition=True, auto_f0_adjust=False, semi_tone_shift=0,
        checkpoint=str(voice['checkpoint']), config=str(runtime_config), fp16=args.device != "mps",
        lora_adapter=str(voice['adapter']) if 'adapter' in voice else None,
    )
    inference.main(options)
    if 'adapter' in voice:
        if adapter_audit is None or not calls or not all(calls.values()):
            raise ValueError('LoRA adapter was not executed at every target layer')
        adapter_audit.update(executed_targets=len(calls), forward_calls=calls)
        write_json(Path(args.output) / 'adapter_load.json', adapter_audit)
        for hook in hooks: hook.remove()

    outputs = list(Path(args.output).glob("vc_*.wav"))
    if len(outputs) != 1:
        raise RuntimeError(f"Expected one conversion WAV, got {outputs}")
    if outputs[0].name != "converted.wav":
        outputs[0].rename(Path(args.output) / "converted.wav")
    write_json(Path(args.output) / 'conversion.json', {**voice_record(voice),
        'python': sys.executable, 'prefix': sys.prefix,
        'runtime_model_config_sha256': sha256(runtime_config),
        'source_sha256': sha256(args.input), 'reference_sha256': sha256(args.reference),
        'steps': args.steps, 'seed': args.seed, 'semitones': 0, 'auto_f0_adjust': False,
        'training_performed': False, 'reference_required': True,
        'adapter_load': adapter_audit})
