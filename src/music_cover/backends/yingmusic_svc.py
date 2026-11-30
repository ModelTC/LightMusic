"""Run the pinned official YingMusic API in a separate base Python process."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import random
import sys
import time
import yaml
from ..audio import sha256
from ..common.io import write_json
from ..common.paths import ROOT
from ..voice import voice_record
from ..voice_weights import check_parameter_coverage
from ..yingmusic import check_assets, resolve_voice, validate_audio, validate_output, OFFICIAL_STEPS


def convert(args):
    if args.steps != OFFICIAL_STEPS:
        raise ValueError('YingMusic-SVC uses the official 100-step inference preset')
    voice = resolve_voice(args.voice_mode, args.voice_profile)
    lock = check_assets()
    source_info, ref_info = validate_audio(args.input, args.reference)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # This child process never shares generic upstream "modules" imports with
    # Seed-VC. Runtime downloads are forbidden; setup verifies all local assets.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    project = ROOT / lock['source']['path']
    sys.path.insert(0, str(project))
    import numpy as np
    import torch
    import my_inference as upstream
    # Both official entry modules assign a relative cache during import.
    os.environ['HF_HUB_CACHE'] = str(ROOT / 'cache/huggingface/hub')
    from huggingface_hub import constants
    constants.HF_HUB_CACHE = os.environ['HF_HUB_CACHE']
    from .seed_vc_runtime import configure_bigvgan_loader
    configure_bigvgan_loader()
    if not torch.cuda.is_available():
        raise RuntimeError('YingMusic-SVC requires an available CUDA device')
    device = torch.device('cuda:0')  # Visible device chosen by the controller.
    torch.cuda.set_device(device)
    torch.cuda.init()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    auxiliary = {(a['repo_id'], a['filename']): ROOT / a['path'] for a in lock['assets']}

    def local_asset(repo_id, model_filename='pytorch_model.bin', config_filename=None):
        if config_filename is not None or (repo_id, model_filename) not in auxiliary:
            raise ValueError(f'Unregistered YingMusic-SVC asset: {repo_id}/{model_filename}')
        return str(auxiliary[repo_id, model_filename])

    upstream.load_custom_model_from_hf = local_asset
    original_loader = upstream.load_checkpoint
    weight_audit = {}

    def checked_loader(model, optimizer, path, **kwargs):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        state = payload['net']
        check_parameter_coverage(model, state)
        result = original_loader(model, optimizer, path, **kwargs)
        for key, network in model.items():
            weights = {name.removeprefix('module.'): value for name, value in state[key].items()}
            parameters = dict(network.named_parameters())
            if not all(torch.equal(value.detach().cpu(), weights[name]) for name, value in parameters.items()):
                raise ValueError(f'YingMusic-SVC loaded parameters differ from checkpoint: {key}')
            weight_audit[key] = {'parameters': len(parameters),
                                 'all_parameters_exactly_matched': True,
                                 'checkpoint_extra_keys': sorted(set(weights) - set(network.state_dict()))}
        return result

    upstream.load_checkpoint = checked_loader
    config = yaml.safe_load(voice['config'].read_text())
    config['model_params']['vocoder']['name'] = str(ROOT / 'models/BigVGAN')
    config['model_params']['speech_tokenizer']['name'] = str(ROOT / 'models/Whisper-small')
    runtime_config = out / 'runtime_model_config.yml'
    runtime_config.write_text(yaml.safe_dump(config, sort_keys=False))
    options = argparse.Namespace(source=str(Path(args.input).resolve()), target=str(Path(args.reference).resolve()),
        output=str(out), expname='native', uuid='yingmusic', checkpoint=str(voice['checkpoint']),
        config=str(runtime_config), diffusion_steps=OFFICIAL_STEPS, length_adjust=1.0,
        inference_cfg_rate=0.7, f0_condition=True, semi_tone_shift=0, fp16=True)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    bundle = upstream.load_models_api(options, device=device)
    torch.cuda.synchronize(device)
    loaded = time.monotonic()
    chunks = []
    original_inference = bundle[0].cfm.inference

    def audited_inference(*values, **kwargs):
        chunks.append({'condition_frames': int(values[0].shape[1]),
                       'prompt_frames': int(values[2].shape[-1]), 'steps': int(values[5])})
        return original_inference(*values, **kwargs)

    bundle[0].cfm.inference = audited_inference
    generated = Path(upstream.run_inference(options, bundle, device=device)).resolve()
    torch.cuda.synchronize(device)
    finished = time.monotonic()
    converted = out / 'converted.wav'
    generated.rename(converted)
    output_info = validate_output(source_info, converted)
    write_json(out / 'conversion.json', {**voice_record(voice),
        'python': sys.executable, 'prefix': sys.prefix,
        'packages': {p: importlib.metadata.version(p) for p in ('torch', 'torchaudio', 'transformers', 'numpy', 'librosa', 'huggingface-hub')},
        'upstream_commit': lock['source']['revision'], 'assets': lock['assets'],
        'runtime_model_config_sha256': sha256(runtime_config), 'weight_load': weight_audit,
        'source_sha256': source_info['sha256'], 'reference_sha256': ref_info['sha256'],
        'source': source_info, 'reference': ref_info, 'output': output_info,
        'effective_reference_frames': ref_info['frames'], 'reference_truncated': False,
        'steps': OFFICIAL_STEPS, 'seed': args.seed, 'semitones': 0, 'auto_f0_adjust': False,
        'length_adjust': 1.0, 'inference_cfg_rate': 0.7, 'f0_condition': True, 'fp16': True,
        'training_performed': False, 'reference_required': True, 'dry_output': True,
        'load_seconds': loaded - started, 'inference_seconds': finished - loaded,
        'rtf': (finished - loaded) / source_info['duration_s'],
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'gpu': torch.cuda.get_device_name(device), 'chunks': chunks})
