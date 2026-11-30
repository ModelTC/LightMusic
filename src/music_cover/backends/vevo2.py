"""Official Vevo2 FM-only SVC, bounded to valid Whisper contexts."""
import importlib.metadata
import math
import os
from pathlib import Path
import random
import sys
import time
from ..audio import decode, sha256
from ..common.io import write_json
from ..common.paths import ROOT
from ..voice import voice_record
from ..vevo2 import (check_assets, resolve_voice, validate_audio, validate_output,
                     chunk_plan, overlap_weights, OFFICIAL_STEPS, SAMPLE_RATE, TOKEN_HOP)


def convert(args):
    if args.steps != OFFICIAL_STEPS:
        raise ValueError('Vevo2 uses the official 32-step FM preset')
    voice = resolve_voice(args.voice_mode, args.voice_profile)
    lock = check_assets()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from .vevo2_compat import load_modules, strict_loader
    module, _ = load_modules()
    import json5
    import numpy as np
    import soundfile as sf
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Vevo2 requires CUDA')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    source = Path(args.input).resolve()
    reference = out / 'reference_native.wav'
    decode(args.reference, reference, rate=SAMPLE_RATE, channels=1)
    source_info, reference_info = validate_audio(source, reference)
    x = sf.read(source, dtype='float32')[0]
    ref = sf.read(reference, dtype='float32')[0]
    ref_padding = (-len(ref)) % TOKEN_HOP
    prompt = out / 'reference_token_grid.wav'
    sf.write(prompt, np.pad(ref, (0, ref_padding)), SAMPLE_RATE, subtype='FLOAT')
    cfg = json5.loads(voice['config'].read_text())
    if (cfg['preprocess']['sample_rate'], cfg['preprocess']['hop_size'],
        cfg['model']['coco']['codebook_size'], cfg['model']['coco']['downsample_rate']) != (24000, 480, 16384, 4):
        raise ValueError('Vevo2 checkpoint configuration changed')
    cfg['model']['coco']['whisper_stats_path'] = str(ROOT / 'models/Vevo2/acoustic_modeling/fm_emilia101k_singnet7k_repa/whisper_stats.pt')
    effective_config = out / 'fmt_config.local.json'
    write_json(effective_config, cfg)
    weights = []
    module.load_checkpoint = strict_loader(weights)
    torch.cuda.reset_peak_memory_stats(device); started = time.monotonic()
    pipeline = module.Vevo2InferencePipeline(
        content_style_tokenizer_ckpt_path=str(ROOT / 'models/Vevo2/tokenizer/contentstyle_fvq16384_12.5hz'),
        fmt_cfg_path=str(effective_config), fmt_ckpt_path=str(voice['checkpoint'].parent),
        vocoder_cfg_path=str(ROOT / 'models/Vevo2/vocoder/config.json'),
        vocoder_ckpt_path=str(ROOT / 'models/Vevo2/vocoder'), device=device)
    if pipeline.ar_model is not None or pipeline.fmt_use_text_as_condition:
        raise ValueError('Expected text-free FM-only Vevo2')
    pipeline.whisper_model.eval().requires_grad_(False)
    original_features = pipeline.extract_whisper_features

    def bounded_features(wavs, frame_lens, spec_perturb=False):
        if wavs.shape[-1] > 30 * 16000 or int(frame_lens.max()) > 1500:
            raise ValueError('Vevo2 Whisper context would be truncated')
        return original_features(wavs, frame_lens, spec_perturb=spec_perturb)

    pipeline.extract_whisper_features = bounded_features
    torch.cuda.synchronize(device); loaded = time.monotonic()
    loading_peak = torch.cuda.max_memory_allocated(device)
    plan = chunk_plan(len(x))
    padded = np.pad(x, (0, plan[-1][1] - len(x)))
    accumulation = np.zeros(len(padded), dtype=np.float64)
    denominator = np.zeros(len(padded), dtype=np.float64)
    chunk_dir = out / 'chunks'; chunk_dir.mkdir(exist_ok=True)
    ledger, calls = [], []
    handle = pipeline.fmt_model.diff_estimator.register_forward_hook(lambda *unused: calls.append(1))
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for i, (a, b) in enumerate(plan):
            source_chunk = chunk_dir / f'{i:03d}_source.wav'
            sf.write(source_chunk, padded[a:b], SAMPLE_RATE, subtype='FLOAT')
            before = len(calls); begin = time.monotonic()
            silent = float(np.max(np.abs(padded[a:b]))) < 1e-6
            if silent:
                generated = np.zeros(b-a, dtype=np.float32)
            else:
                wave = pipeline.inference_fm(src_wav_path=str(source_chunk),
                    timbre_ref_wav_path=str(prompt), use_pitch_shift=False,
                    whisper_spec_perturb=False, flow_matching_steps=OFFICIAL_STEPS,
                    display_audio=False)
                generated = wave.squeeze().float().cpu().numpy()
                if generated.ndim != 1 or len(generated) != b-a or not np.isfinite(generated).all():
                    raise ValueError(f'Vevo2 native chunk length/values differ at {i}: {generated.shape}, expected {b-a}')
                if len(calls)-before != 2 * OFFICIAL_STEPS:
                    raise ValueError('Vevo2 FM forward count differs from official CFG sampling')
            sf.write(chunk_dir / f'{i:03d}_converted.wav', generated, SAMPLE_RATE, subtype='FLOAT')
            w = overlap_weights(plan, i)
            accumulation[a:b] += generated * w
            denominator[a:b] += w
            row = {'index': i, 'start_sample': a, 'end_sample': b,
                   'start_s': a/SAMPLE_RATE, 'end_s': b/SAMPLE_RATE,
                   'native_frames': len(generated), 'decoder_forward_calls': len(calls)-before,
                   'silent_input_bypassed': silent, 'seconds': time.monotonic()-begin}
            ledger.append(row)
            print('Vevo2 chunk', i+1, '/', len(plan), row, flush=True)
    handle.remove()
    if not np.all(denominator > 0):
        raise ValueError('Vevo2 has uncovered output samples')
    generated = (accumulation / denominator)[:len(x)].astype(np.float32)
    converted = out / 'converted.wav'
    sf.write(converted, generated, SAMPLE_RATE, subtype='FLOAT')
    result = validate_output(source_info, converted)
    torch.cuda.synchronize(device); finished = time.monotonic()
    write_json(out / 'conversion.json', {**voice_record(voice),
        'python': sys.executable, 'prefix': sys.prefix,
        'packages': {p: importlib.metadata.version(p) for p in ('torch','torchaudio','transformers','numpy','librosa','openai-whisper','json5')},
        'upstream_commit': lock['source']['revision'], 'assets': lock['assets'],
        'compatibility': {'implementation': 'vevo2_scoped_optional_imports_v1',
            'attention': 'upstream_OldLlamaAttention', 'causal': False, 'kv_cache': False,
            'base_environment_modified': False, 'parameter_math_changed': False},
        'compatibility_sha256': sha256(Path(__file__).with_name('vevo2_compat.py')),
        'weight_load': weights, 'source_sha256': sha256(source),
        'reference_sha256': sha256(args.reference), 'native_reference_sha256': sha256(reference),
        'source': source_info, 'reference': reference_info, 'output': result,
        'reference_truncated': False, 'reference_padding_samples': ref_padding,
        'reference_effective_samples': len(ref)+ref_padding,
        'source_padding_samples': len(padded)-len(x), 'uncovered_samples': 0,
        'steps': OFFICIAL_STEPS, 'seed': args.seed, 'semitones': 0,
        'auto_f0_adjust': False, 'inference_cfg_rate': 1., 'rescale_cfg': .75,
        'fp16': False, 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
        'training_performed': False, 'dry_output': True, 'rms_normalization': False,
        'chunks': ledger, 'chunk_policy': '24s token-grid windows; >=0.64s overlap; cosine overlap-add; exact final trim',
        'load_seconds': loaded-started, 'inference_seconds': finished-loaded,
        'load_peak_cuda_allocated_bytes': loading_peak,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'gpu': torch.cuda.get_device_name(device)})
