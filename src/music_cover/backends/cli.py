"""One isolated process per backend; no heavyweight imports in the controller."""
import argparse
import importlib
import json
import time
from pathlib import Path

OPERATIONS = {
    'convert_vevo2': ('vevo2', 'convert', False),
    'transcribe': ('sheetsage', 'transcribe', False),
    'transcribe_final': ('sheetsage', 'transcribe', False),
    'cover': ('yue', 'cover', False),
    'lead': ('lead_duo', 'lead', False),
    'separate': ('separator', 'separate', False),
    'svc_metrics': ('svc_metrics', 'evaluate', True),
    'convert_svc': ('so_vits_svc', 'convert', True),
    'convert_rvc': ('rvc', 'convert', True),
    'convert_fish': ('fish_diffusion', 'convert', True),
    'convert': ('seed_vc', 'convert', False),
    'convert_soulx': ('soulx_singer_svc', 'convert', False),
    'convert_yingmusic': ('yingmusic_svc', 'convert', False),
    'convert_candidates': ('voice_candidates', 'generate', True),
    'pitch': ('rmvpe', 'pitch', False),
    'review_stems': ('review_stems', 'separate_review', True),
    'review_midi': ('midi', 'transcribe_stems', True),
    'review_package': ('package', 'build_review_package', True),
    'evaluate': ('evaluation', 'evaluate', True),
    'evaluate_voice': ('voice_metrics', 'evaluate_voice', True),
    'validate_delivery': ('evaluation', 'validate_delivery', True),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=OPERATIONS)
    for name in ['input', 'request', 'score', 'reference']:
        parser.add_argument('--' + name)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps'])
    parser.add_argument('--memory-budget-gib', type=float)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--voice-mode', choices=['zero_shot', 'finetuned', 'lora'], default='zero_shot')
    parser.add_argument('--voice-profile')
    parser.add_argument('--lora-adapter', help='Isolated validation only; requires --checkpoint and --model-config')
    parser.add_argument('--checkpoint')
    parser.add_argument('--model-config')
    args = parser.parse_args()
    from ..runtime import DEVICE_OPERATIONS, ForwardAudit, MemoryMonitor, memory_budget, resolve_device
    module, function, request_api = OPERATIONS[args.stage]
    device_aware = args.stage in DEVICE_OPERATIONS
    if not device_aware and (args.device is not None or args.memory_budget_gib is not None):
        parser.error(f'{args.stage} does not accept --device or --memory-budget-gib')
    Path(args.output).mkdir(parents=True, exist_ok=True)
    function = getattr(importlib.import_module('music_cover.backends.' + module), function)
    start = time.monotonic()
    if request_api:
        if not args.request:
            parser.error(f'{args.stage} requires --request')
        request = json.loads(Path(args.request).read_text())
        arguments = (request, Path(args.output))
    else:
        arguments = (args,)

    if device_aware:
        args.device = resolve_device(args.device or 'cuda')
        if request_api:
            request['device'] = args.device
        if args.device == 'cuda' and args.stage != 'cover' and args.memory_budget_gib is not None:
            parser.error(f'{args.stage} does not support --memory-budget-gib on CUDA')
        args.memory_budget_gib = memory_budget(args.memory_budget_gib, args.device)
    if device_aware and args.device == 'mps':
        if args.stage == 'review_stems':
            request['memory_budget_gib'] = args.memory_budget_gib
        monitor = MemoryMonitor(args.device, args.memory_budget_gib)
        audit = ForwardAudit(args.device)
        try:
            with monitor, audit:
                result = function(*arguments)
            diagnostic_failed = args.stage == 'evaluate_voice' and result['evaluation_status'] == 'failed'
            if not audit.layers and not diagnostic_failed:
                raise RuntimeError('No learned-layer MPS forward observed')
        finally:
            from ..common.io import write_json
            write_json(Path(args.output) / f'runtime-{args.stage}.json', {**monitor.report(), 'forward_layers': audit.layers})
    else:
        function(*arguments)
    print(json.dumps({'stage': args.stage, 'wall_seconds': time.monotonic() - start}), flush=True)


if __name__ == '__main__':
    main()
