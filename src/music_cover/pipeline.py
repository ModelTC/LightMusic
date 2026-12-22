"""Public CLI; execution lives in engine.py and individual modules/."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import re
import uuid
from pathlib import Path
import yaml

from .audio import sha256
from .engine import Pipeline
from .runtime import CUDA_DEFAULT_GPU, memory_budget
from .common.io import write_json as write_json
from .common.lyrics import clean_lyrics as clean_lyrics
from .common.voice_config import stage_artifacts
from .common.paths import ROOT, RunPaths
from .common.resources import backend_environment, environment_for, preflight as check_resources
from .modules import load_modules, IDS, active_ids, normalize, validate_config
from .modules.voice_conversion import BACKENDS
from .voice import merge_voice_config
from .vocal_routing import route_for

DEFAULT_REQUEST = {'name': 'cover', 'seed': 42, 'steps': 30, 'gpu': None, 'device': 'cuda', 'memory_budget_gib': None, 'reference_start': 0.0,
                   'reference_duration': 15.0, 'transpose': '0', 'review': True,
                   'vocal_mode': 'both', 'both_strategy': 'joint'}
REQUEST_KEYS = set(DEFAULT_REQUEST) | {'song', 'lyrics', 'reference', 'style', 'arrangement', 'backing_voice_profile', 'backing_reference'}


def pitch_inputs_match(request, paths, stages):
    """Check the recording, reference crop and range references used by the saved plan."""
    prepared = stages.get('00_prepare', {})
    pitch = stages['02_pitch_adaptation']
    if prepared.get('status') != 'succeeded':
        return False
    for key, param in [('reference_start', 'start'), ('reference_duration', 'duration')]:
        if request[key] != prepared['params'][param]:
            return False
    prepare_inputs = read_config(Path(prepared['attempt']) / 'inputs.json')['artifacts']
    pitch_inputs = read_config(Path(pitch['attempt']) / 'inputs.json')['artifacts']
    for key, role in [('song', 'source'), ('reference', 'reference')]:
        current = paths.resolve(request[key])
        recorded = prepare_inputs[key]
        if (current != paths.resolve(recorded['path']) or not current.is_file()
                or sha256(current) != recorded['sha256']
                or prepared['outputs'][role]['sha256'] != pitch_inputs[role]['sha256']):
            return False
    for key, row in pitch_inputs.items():
        if key.startswith('range_reference_'):
            source = paths.resolve(row['path'])
            if not source.is_file() or sha256(source) != row['sha256']:
                return False
    return True


def preflight_original_transposition(request, paths, selected, pitch_params, force):
    from .modules.vocal_separation import check_transposition_tools

    semitones = request['transpose']
    if semitones == 'auto':
        stage = '02_pitch_adaptation'
        state = paths.restore_state()
        stages = state.get('stages', {})
        record = stages.get(stage, {})
        if (record.get('status') != 'succeeded' or record.get('params') != pitch_params
                or (force and stage in selected) or not pitch_inputs_match(request, paths, stages)):
            print('Automatic pitch not yet verified: a nonzero result requires Rubber Band R3 and the FFmpeg rubberband filter.')
            return
        plan = stage_artifacts(state, stage, ['plan'])['plan']
        semitones = json.loads(plan.read_text())['applied_semitones']
    if int(semitones):
        check_transposition_tools()


def apply_request_overrides(request, overrides):
    if overrides.get('device', request['device']) != request['device']:
        for key in ('gpu', 'memory_budget_gib'):
            request[key] = None
    request.update(overrides)


def read_config(path):
    value = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(value, dict): raise ValueError(f'Configuration must be a mapping: {path}')
    return value


def module_config(root=ROOT):
    root = Path(root)
    pipeline = read_config(root / 'configs/pipeline.yaml')
    modules = {m.ID: dict(m.DEFAULTS) for m in load_modules()}
    for stage, path in pipeline.get('module_configs', {}).items():
        modules[normalize(stage)].update(read_config(root / path))
    return pipeline.get('request', {}), modules


def select_stages(request, *, stage=None, start=None, until=None):
    active = active_ids(request)
    first = normalize(stage or start) if stage or start else active[0]
    last = normalize(stage or until) if stage or until else active[-1]
    if first not in active or last not in active:
        raise ValueError('Requested stage is disabled for this workflow')
    begin, end = active.index(first), active.index(last)
    if begin > end:
        raise ValueError('--from must not follow --until')
    return active[begin:end + 1]


def preflight(review=True):
    request = {**DEFAULT_REQUEST, 'review': review}
    modules = load_modules()
    check_resources(ROOT, [b for m in modules if m.ID in active_ids(request) for b in m.backends(request, m.DEFAULTS)], mp3=True)


def main():
    parser = argparse.ArgumentParser(description='分模块音乐改编：显式中间产物、单步执行与断点续跑')
    parser.add_argument('--demo', action='store_true')
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument('--run', type=Path, help='指定新建或继续的模块化运行目录')
    runs.add_argument('--resume', type=Path, help='--run 的兼容别名；历史 v0.1 目录保持只读')
    parser.add_argument('--config', type=Path, help='任务 YAML/JSON，包含 request 与可选 modules 覆盖')
    parser.add_argument('--stage', help='只执行一个模块，要求上游产物完整且参数未失效')
    parser.add_argument('--from', dest='start', help='从该模块开始，校验并复用更早的依赖')
    parser.add_argument('--until', help='执行到该模块后停止')
    parser.add_argument('--force', action='store_true', help='选中的模块创建新 attempt；上游仍校验复用')
    parser.add_argument('--plan', action='store_true', help='只打印模块依赖和环境需求，不创建运行目录')
    parser.add_argument('--list-stages', action='store_true')
    parser.add_argument('--status', action='store_true', help='读取 --run 的状态')
    parser.add_argument('--lyrics', help='UTF-8 歌词文件，保留原编曲时可省略，生成新编曲时必填')
    for name in ['song', 'reference', 'style', 'name', 'gpu']:
        parser.add_argument('--' + name)
    for name in ['seed', 'steps']:
        parser.add_argument('--' + name, type=int)
    for name in ['reference-start', 'reference-duration']:
        parser.add_argument('--' + name, type=float)
    parser.add_argument('--transpose', help='0 保持原调，auto 自适应，或指定 -12 到 12 半音')
    parser.add_argument('--vocal-mode', choices=['both', 'lead', 'backing'], help='主伴唱都换、仅换主唱或仅换伴唱')
    parser.add_argument('--both-strategy', choices=['joint', 'separate'], help='总人声统一换声或分轨独立换声')
    parser.add_argument('--backing-voice-profile', help='伴唱的独立音色档案或 YingMusic LoRA 权重，使用与主唱相同的后端及模式')
    parser.add_argument('--backing-reference', help='伴唱独立参考音频，从头截取 reference-duration 秒')
    parser.add_argument('--arrangement', choices=['generated', 'original'], help='生成新编曲或保留原编曲')
    parser.add_argument('--review', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--device', choices=['cuda', 'mps'])
    parser.add_argument('--memory-budget-gib', type=float)
    parser.add_argument('--preflight', action='store_true', help='只检查选中模块的依赖')
    parser.add_argument('--voice-backend', choices=BACKENDS, help='Official presets: YingMusic 100 steps; SoulX/Vevo2 32 steps')
    parser.add_argument('--voice-mode', choices=['zero_shot', 'finetuned', 'lora'])
    parser.add_argument('--voice-reference-policy', choices=['task', 'profile'], help='Use the exported reference with Seed-VC LoRA')
    parser.add_argument('--voice-profile', help='音色档案 voice.json，YingMusic LoRA 使用 adapter.pt 或 model.pt')
    parser.add_argument('--voice-candidates', type=int, help='微调推理候选数，默认 3')
    parser.add_argument('--voice-candidate-seeds', type=int, nargs='+', help='明确指定每个微调候选的随机种子')
    args = parser.parse_args()
    if args.list_stages:
        print('\n'.join(IDS))
        return
    if args.stage and (args.start or args.until): parser.error('--stage cannot be combined with --from/--until')
    if args.demo and args.resume: parser.error('--demo and --resume cannot be combined')
    run = args.run or args.resume
    if run: run = (ROOT / run.expanduser()).resolve()
    if args.status:
        if not run: parser.error('--status requires --run')
        print((run / 'stage_state.json').read_text())
        return
    try:
        default_request, configs = module_config()
        request = {**DEFAULT_REQUEST, **default_request}
        paths = RunPaths(ROOT, run)
        if args.demo:
            request.update(json.loads((ROOT / 'configs/demo.json').read_text()))
        if run and (run / 'request.json').exists():
            state = json.loads((run / 'stage_state.json').read_text())
            if state.get('schema_version') != 2:
                parser.error('历史 v0.1 运行目录保留不动。请指定新的 --run，或不传 --run 自动创建。')
            paths = RunPaths(ROOT, run, state)
            previous = json.loads((run / 'request.json').read_text())
            request.update(previous)
            request['vocal_mode'] = previous.get('vocal_mode', 'lead')
            request['device'] = previous.get('device', 'cuda')
            saved = read_config(run / 'config.resolved.json')
            for stage, values in saved.get('modules', {}).items(): configs[stage].update(values)
        if args.config:
            path = (ROOT / args.config.expanduser()).resolve()
            task = read_config(path)
            unknown = set(task) - {'request', 'modules'}
            if unknown: parser.error(f'Unknown task sections: {sorted(unknown)}')
            apply_request_overrides(request, task.get('request', {}))
            for stage, values in task.get('modules', {}).items():
                stage = normalize(stage)
                if stage == '05_voice_conversion':
                    configs[stage] = merge_voice_config(configs[stage], values)
                else:
                    configs[stage].update(values)
        if set(request) - REQUEST_KEYS: parser.error(f'Unknown request keys: {sorted(set(request) - REQUEST_KEYS)}')
        voice_overrides = {key: value for key, value in {
            'backend': args.voice_backend, 'mode': args.voice_mode, 'voice_profile': args.voice_profile,
            'reference_policy': args.voice_reference_policy,
            'candidate_count': args.voice_candidates, 'candidate_seeds': args.voice_candidate_seeds,
        }.items() if value is not None}
        configs['05_voice_conversion'] = merge_voice_config(configs['05_voice_conversion'], voice_overrides)
        if configs['05_voice_conversion']['mode'] == 'zero_shot':
            configs['05_voice_conversion']['voice_profile'] = None
        elif configs['05_voice_conversion'].get('voice_profile'):
            configs['05_voice_conversion']['voice_profile'] = paths.project_relative(configs['05_voice_conversion']['voice_profile'])
        cli_overrides = {key: getattr(args, key) for key in REQUEST_KEYS if getattr(args, key, None) is not None}
        apply_request_overrides(request, cli_overrides)
        if request['device'] not in {'mps', 'cuda'}:
            raise ValueError('device must be cuda or mps')
        if request.get('memory_budget_gib') is not None:
            memory_budget(request['memory_budget_gib'], request['device'])
        for name in ('backing_voice_profile', 'backing_reference'):
            if request.get(name):
                request[name] = paths.project_relative(request[name])
        route = route_for(request)
        request['transpose'] = str(request['transpose'])
        if request['transpose'] != 'auto':
            value = int(request['transpose'])
            if not -12 <= value <= 12: raise ValueError('transpose must be auto or -12..12')
            request['transpose'] = str(value)
        if not isinstance(request['review'], bool): raise ValueError('review must be true or false')
        if not math.isfinite(request['reference_start']) or not math.isfinite(request['reference_duration']) or request['reference_start'] < 0 or not 1 <= request['reference_duration'] <= 25:
            raise ValueError('reference start must be >= 0; duration must be between 1 and 25 seconds')
        if not isinstance(request['steps'], int) or isinstance(request['steps'], bool) or not 1 <= request['steps'] <= 200: raise ValueError('steps must be between 1 and 200')
        if not isinstance(request['seed'], int) or isinstance(request['seed'], bool) or not 0 <= request['seed'] < 2**32: raise ValueError('seed must be between 0 and 2**32 - 1')
        selected = select_stages(request, stage=args.stage, start=args.start, until=args.until)
        if request['device'] == 'mps' and request.get('gpu') is not None:
            raise ValueError('--gpu cannot be combined with the selected MPS device')
        modules = {m.ID: m for m in load_modules()}
        if args.plan or args.preflight:
            effective = {name: validate_config(module, request, configs[name]) for name, module in modules.items()}
        backends = {name: modules[name].backends(request, configs[name]) for name in selected}
        selected_backends = {backend for group in backends.values() for backend in group}
        if request['device'] == 'mps':
            for backend in sorted(selected_backends):
                environment_for(backend, 'mps')
        if args.plan:
            style_stage = '03_style_generation'
            if style_stage in selected:
                configs[style_stage]['memory_budget_gib'] = effective[style_stage]['memory_budget_gib']
            print(json.dumps({'selected': selected, 'route': route, 'transpose': request['transpose'],
                'backing_voice_profile': request.get('backing_voice_profile'), 'backing_reference': request.get('backing_reference'), 'modules': {name: {'depends_on': modules[name].requires(request),
                'backends': backends[name], 'config': configs[name]} for name in selected},
                'note': 'This is a static execution plan. Cache checks happen when running.'}, ensure_ascii=False, indent=2))
            return
        if request['device'] == 'cuda' and request.get('gpu') is None:
            request['gpu'] = CUDA_DEFAULT_GPU
        if request['device'] == 'mps':
            if '02_pitch_adaptation' in selected and request['transpose'] != '0':
                from .pitch import ABC_HELPER
                if not ABC_HELPER.is_file():
                    raise FileNotFoundError('ABC transposition requires git submodule update --init -- third_party/YuE')
        if args.preflight:
            if '05_voice_conversion' in selected:
                from .voice import resolve_voice
                c = configs['05_voice_conversion']
                if route != 'backing' or not request.get('backing_voice_profile'):
                    resolve_voice(c['mode'], c['voice_profile'], backend=c['backend'])
                if request.get('backing_voice_profile'):
                    resolve_voice(c['mode'], request['backing_voice_profile'], backend=c['backend'])
                if request.get('backing_reference') and not paths.resolve(request['backing_reference']).is_file():
                    raise FileNotFoundError(request['backing_reference'])
            environment = backend_environment(ROOT, request)
            check_resources(ROOT, selected_backends, mp3='06_mix' in selected,
                            device=request['device'], environment=environment)
            if '04_vocal_separation' in selected and request.get('arrangement') == 'original':
                pitch = modules['02_pitch_adaptation']
                preflight_original_transposition(request, paths, selected, effective[pitch.ID], args.force)
            print('Selected module preflight OK')
            return
        if request.get('arrangement') == 'original':
            required = ['song', 'reference']
            request.setdefault('style', 'original arrangement')
            if not request.get('lyrics'):
                request.pop('lyrics', None)
        else:
            required = ['song', 'lyrics', 'reference', 'style']
        for key in required:
            if not request.get(key): parser.error(f'--{key} is required (or use --config / --demo)')
        for name in ('song', 'lyrics', 'reference', 'backing_voice_profile', 'backing_reference'):
            if request.get(name) and not paths.resolve(request[name]).is_file():
                parser.error(f'File does not exist: {request[name]}')
        if run is None:
            name = re.sub(r'[^\w-]+', '_', request['name'])[:60]
            run = ROOT / 'runs' / (dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + name + '_' + uuid.uuid4().hex[:6])
        print(f'RUN: {run}', flush=True)
        with Pipeline(run, request, configs) as pipeline:
            pipeline.run_all(selected, force=args.force)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
