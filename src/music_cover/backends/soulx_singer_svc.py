"""Pinned official SoulX SVC inference in the existing base interpreter."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from ..audio import decode, sha256, inspect_audio
from ..common.io import write_json
from ..common.paths import ROOT
from ..voice import voice_record
from ..soulx import (check_assets, resolve_voice, validate_audio, validate_f0,
                     validate_output, f0_frames, bound_segments, OFFICIAL_STEPS, SAMPLE_RATE, HOP)


def convert(args):
    if args.steps != OFFICIAL_STEPS:
        raise ValueError('SoulX-Singer-SVC uses the official 32-step preset')
    voice = resolve_voice(args.voice_mode, args.voice_profile)
    lock = check_assets()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    source_root = ROOT / lock['source']['path']
    sys.path.insert(0, str(source_root))
    import numpy as np
    import soundfile as sf
    import torch
    import librosa
    from omegaconf import OmegaConf
    from .soulx_compat import configure_local_whisper, adapt_model, load_f0_module
    if not torch.cuda.is_available(): raise RuntimeError('SoulX requires CUDA')
    device = torch.device('cuda:0'); torch.cuda.set_device(device)
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    source = Path(args.input).resolve()
    reference = out / 'reference_native.wav'
    decode(args.reference, reference, rate=SAMPLE_RATE, channels=1)
    source_info, ref_info = validate_audio(source, reference)
    waves = [sf.read(p, dtype='float32', always_2d=True)[0][:, 0] for p in (source, reference)]
    started = time.monotonic(); torch.cuda.reset_peak_memory_stats(device)
    f0_module = load_f0_module(source_root)
    extractor = f0_module.F0Extractor(str(ROOT / 'models/RMVPE/rmvpe.pt'), device=str(device),
        max_duration=math.ceil(source_info['duration_s']) + 1, verbose=False)
    pitches, f0_audit = [], {}
    for role, path, info in zip(('source', 'reference'), (source, reference), (source_info, ref_info)):
        audio16, _ = librosa.load(path, sr=16000, mono=True)
        raw = extractor.model.infer_from_audio(audio16, thred=.03)
        f0 = extractor.interpolate_f0(raw, info['frames'], SAMPLE_RATE,
            target_sr=SAMPLE_RATE, hop_size=HOP, max_duration=math.ceil(info['duration_s']) + 1)
        delta = f0_frames(info['frames']) - len(f0)
        if abs(delta) > 1: raise ValueError('Unexpected F0 grid length difference')
        if delta > 0: f0 = np.pad(f0, (0, delta))
        elif delta < 0: f0 = f0[:f0_frames(info['frames'])]
        f0 = f0.astype(np.float32)
        f0_audit[role] = {**validate_f0(f0, info['frames'], reference=role == 'reference'),
                          'rounding_adjustment_frames': delta}
        np.save(out / f'{role}_f0.npy', f0)
        pitches.append(f0)
    torch.cuda.synchronize(device)
    pitch_finished = time.monotonic()
    f0_peak = torch.cuda.max_memory_allocated(device)
    del extractor
    torch.cuda.empty_cache()
    configure_local_whisper(ROOT / 'models/Whisper-base', device)
    from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
    config = OmegaConf.load(voice['config'])
    if (config.audio.sample_rate, config.audio.hop_size, config.infer.n_steps, config.infer.cfg) != (24000, 480, 32, 3):
        raise ValueError('Pinned SoulX configuration differs from official preset')
    model = SoulXSingerSVC(config)
    before = {k: tuple(v.shape) for k, v in model.named_parameters()}
    compatibility = adapt_model(model)
    assert before == {k: tuple(v.shape) for k, v in model.named_parameters()}
    checkpoint = torch.load(voice['checkpoint'], map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(checkpoint, strict=True)
    parameters = dict(model.named_parameters())
    if not all(torch.equal(p.detach().cpu(), checkpoint[k]) for k, p in parameters.items()):
        raise ValueError('SoulX loaded parameters differ from the official checkpoint')
    weight_audit = {'strict_load': True, 'parameters': len(parameters),
        'all_parameters_exactly_matched_before_half': True,
        'checkpoint_tensor_count': len(checkpoint)}
    del checkpoint
    model.eval().requires_grad_(False).to(device).half()
    model.mel.float()
    model.whisper_encoder.model.eval().requires_grad_(False)
    native_source = torch.from_numpy(waves[0]).unsqueeze(0).to(device)
    native_reference = torch.from_numpy(waves[1]).unsqueeze(0).to(device)
    gt_f0, pt_f0 = [torch.from_numpy(x).unsqueeze(0).to(device) for x in pitches]
    segmentation_changes = []
    original_builder = model.build_vocal_segments

    def bounded_builder(*args, **kwargs):
        official_overlaps, official_segments = original_builder(*args, **kwargs)
        safe_overlaps, safe_segments, changes = bound_segments(official_overlaps, official_segments)
        return safe_overlaps, safe_segments

    if source_info['frames'] < SAMPLE_RATE * 30:
        overlaps = segments = [(0., source_info['duration_s'])]
    else:
        official_overlaps, official_segments = original_builder(gt_f0, f0_rate=50,
            uv_frames_th=10, min_duration_sec=15., max_duration_sec=30.)
        overlaps, segments, segmentation_changes = bound_segments(official_overlaps, official_segments)
        if not segments: raise ValueError('No valid SoulX singing segments')
        model.build_vocal_segments = bounded_builder
        print('SoulX bounded segment adjustments:', segmentation_changes, flush=True)
    ledger, native_lengths, calls = [], [], []
    original_segment = model.infer_segment

    def vocal_hook(module, inputs, output):
        native_lengths.append(int(output.shape[-1]))

    def decoder_hook(module, inputs, output):
        calls.append(1)

    handles = [model.vocoder.register_forward_hook(vocal_hook),
               model.cfm_decoder.model.diff_estimator.register_forward_hook(decoder_hook)]

    def audited_segment(*values, **kwargs):
        if values: raise ValueError('Unexpected SoulX segment call contract')
        idx = len(ledger)
        count = int(kwargs['gt_wav'].shape[-1])
        if count > 30 * SAMPLE_RATE: raise ValueError('SoulX segment exceeds Whisper context')
        if kwargs['pt_f0'].shape[-1] < kwargs['pt_mel'].shape[1]:
            raise ValueError('Reference F0 shorter than prompt Mel')
        call_start = len(calls)
        result = original_segment(**kwargs)
        delta = native_lengths[-1] - count
        if abs(delta) > HOP: raise ValueError('Vocoder length mismatch before upstream padding')
        if not torch.isfinite(result).all(): raise ValueError('Nonfinite SoulX segment')
        ledger.append({'input_range_s': list(overlaps[idx]), 'write_range_s': list(segments[idx]),
            'input_frames': count, 'raw_vocoder_frames': native_lengths[-1],
            'native_trim_or_pad_frames': delta, 'decoder_forward_calls': len(calls) - call_start,
            'steps': kwargs['n_steps'], 'cfg': kwargs['cfg']})
        print('SoulX segment', len(ledger), '/', len(segments), ledger[-1], flush=True)
        return result

    model.infer_segment = audited_segment
    torch.cuda.synchronize(device); loaded = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        generated, actual_shift = model.infer(pt_wav=native_reference, gt_wav=native_source,
            pt_f0=pt_f0, gt_f0=gt_f0, auto_shift=False, pitch_shift=0,
            n_steps=OFFICIAL_STEPS, cfg=3.0, use_fp16=True)
    torch.cuda.synchronize(device); finished = time.monotonic()
    for handle in handles: handle.remove()
    if actual_shift != 0 or len(ledger) != len(segments): raise ValueError('Unexpected SoulX shift/segment count')
    covered = np.zeros(len(pitches[0]), dtype=bool)
    for a, b in segments: covered[round(a * 50):round(b * 50)] = True
    omitted_voiced = int(np.sum((pitches[0] > 0) & ~covered))
    converted = out / 'converted.wav'
    sf.write(converted, generated.squeeze().float().cpu().numpy(), SAMPLE_RATE, subtype='FLOAT')
    output_info = validate_output(source_info, converted)
    write_json(out / 'conversion.json', {**voice_record(voice),
        'python': sys.executable, 'prefix': sys.prefix,
        'packages': {p: importlib.metadata.version(p) for p in ('torch','torchaudio','transformers','numpy','librosa','huggingface-hub')},
        'upstream_commit': lock['source']['revision'], 'assets': lock['assets'],
        'compatibility': compatibility, 'compatibility_sha256': sha256(Path(__file__).with_name('soulx_compat.py')),
        'weight_load': weight_audit, 'source_sha256': sha256(source),
        'reference_sha256': sha256(args.reference), 'native_reference_sha256': sha256(reference),
        'source': source_info, 'reference': ref_info, 'output': output_info,
        'reference_truncated': False, 'steps': OFFICIAL_STEPS, 'seed': args.seed,
        'semitones': actual_shift, 'auto_f0_adjust': False, 'inference_cfg_rate': 3.,
        'fp16': True, 'mel_fp32': True, 'training_performed': False, 'dry_output': True,
        'f0': f0_audit, 'chunks': ledger, 'segmentation_adjustments': segmentation_changes,
        'omitted_voiced_frames': omitted_voiced,
        'warnings': ['official_segment_filter_omitted_voiced_frames'] if omitted_voiced else [],
        'f0_seconds': pitch_finished - started, 'load_seconds': loaded - pitch_finished,
        'inference_seconds': finished - loaded, 'rtf': (finished - loaded) / source_info['duration_s'],
        'f0_peak_cuda_allocated_bytes': f0_peak,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device),
        'gpu': torch.cuda.get_device_name(device)})
