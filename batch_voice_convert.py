#!/usr/bin/env python3
"""Batch voice conversion for a configured LightMusic checkout (Linux/CUDA)."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from batch_lm.separate import REVISION, digest, publish

ROOT = Path(__file__).resolve().parent
EXT = {'.mp3', '.flac', '.wav', '.m4a', '.ogg', '.aac', '.opus', '.aif', '.aiff', '.wma'}
NAMES = {'rvc': '01_RVC', 'svc': '02_so-vits-svc'}
MODEL_PATHS = ('rvc_model', 'svc_model', 'rvc_config', 'svc_config')


def voice_arguments(parser):
    parser.add_argument('--backend', choices=['rvc', 'svc', 'so-vits-svc', 'sovits', 'yingmusic_svc', 'both'])
    parser.add_argument('--model_path', '--model-path', type=Path, help='单模型的推理权重')
    parser.add_argument('--yingmusic-reference', type=Path, help='YingMusic 音色参考，44.1 kHz 单声道，1 到 25 秒')
    parser.add_argument('--yingmusic-adapter', type=Path, help='YingMusic 独立 LoRA adapter.pt，与 --model-path 互斥')
    for name in MODEL_PATHS:
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--index_path', type=Path, help='RVC 的 FAISS 索引')
    parser.add_argument('--no_index', action='store_true', help='关闭 RVC 检索')
    parser.add_argument('--speaker', help='多音色 SVC 的说话人名')
    parser.add_argument('--vocal-mode', choices=['both', 'lead', 'backing'], help='全部人声、仅主唱、仅伴唱')
    parser.add_argument('--both-strategy', choices=['joint', 'separate'], help='全部换声时，统一换声或分别换声')
    parser.add_argument('--solo', action='store_true', help='兼容旧参数，等价于 --vocal-mode both --both-strategy joint')
    parser.add_argument('--transpose', help='0 保持原调，auto 采用音区匹配建议，或 -12 到 +12 的整数半音')
    parser.add_argument('--range-reference', help='自动移调的参考音频路径')
    parser.add_argument('--backing-model', help='独立伴唱权重，使用与主唱相同的推理后端')
    parser.add_argument('--backing-config', help='伴唱模型配置文件')
    parser.add_argument('--backing-index', help='伴唱 RVC 索引')
    parser.add_argument('--backing-speaker', help='多音色 SVC 伴唱说话人')


def parse():
    ap = argparse.ArgumentParser(description='LightMusic 纯翻唱批处理，支持选轨、独立音色和移调')
    local_config = ROOT / 'configs/local/batch.json'
    ap.add_argument('--defaults', type=Path,
                     default=local_config if local_config.is_file() else ROOT / 'configs/batch_voice.json')
    ap.add_argument('--input_dir', '--input-dir', type=Path, help='输入歌曲目录，递归扫描')
    ap.add_argument('--output_dir', '--output-dir', type=Path, help='成品目录')
    voice_arguments(ap)
    ap.add_argument('--gpu', help='可见 GPU，例如 0')
    ap.add_argument('--overwrite', action='store_true', help='重新生成，允许覆盖已有成品')
    ap.add_argument('--cache_dir', type=Path, help='显式保留分离缓存供后续复用')
    ap.add_argument('--audit_dir', type=Path, help='额外保留转换干声供评估')
    ap.add_argument('--stage', choices=['all','separate','convert'], default='all')
    ap.add_argument('--wait_seconds', type=int, default=0, help='convert 阶段等候并行分离的最长秒数')
    ap.add_argument('--shard', default='1/1', help='按排序切分，例如 1/3、2/3、3/3')
    ap.add_argument('--dry_run', action='store_true', help='仅预检输入和权重')
    args = ap.parse_args()
    if args.stage != 'all' and not args.cache_dir:
        ap.error('分阶段执行必须传入相同的 --cache_dir')
    if args.no_index and args.index_path:
        ap.error('--no_index 和 --index_path 互斥')
    return args


def resolve(p):
    return Path(p).expanduser().resolve()


def companion(model, override, names):
    if override:
        return resolve(override)
    dirs = [model.parent]
    if model.parent.name in ('checkpoints', 'weights'):
        dirs.append(model.parent.parent)
    for directory in dirs:
        for name in names:
            if (directory/name).is_file():
                return directory/name
    raise FileNotFoundError(f'{model} 未找到配套 {names}，请显式指定')


def config(kind, args, defaults):
    if kind == 'yingmusic_svc':
        from batch_lm.yingmusic import voice_config
        return voice_config(args, ROOT)
    entry = defaults[kind]
    model = resolve(args.model_path or getattr(args, kind+'_model') or ROOT/entry['model'])
    cfg = companion(model, getattr(args, kind+'_config'), ['model_config.json','config.json'])
    spec = json.loads(cfg.read_text())
    idx = speaker = None
    if kind == 'rvc':
        from music_cover.rvc import check_config, validate_settings
        check_config(spec)
        settings = validate_settings({**entry['settings'], 'index_rate': 0} if args.no_index else entry['settings'])
        if settings['index_rate'] > 0:
            idx = companion(model, args.index_path, ['added.index', model.stem+'.index'])
    else:
        from music_cover.svc import check_model_config, validate_settings
        settings = validate_settings(entry['settings'])
        speakers = list(spec['spk'])
        if not args.speaker and len(speakers) != 1:
            raise ValueError('请用 --speaker 指定音色')
        speaker = args.speaker or speakers[0]
        check_model_config(spec, speaker)
    paths = {'model':model, 'config':cfg, 'index':idx}
    return dict(backend=kind, solo=args.solo, settings=settings, speaker=speaker,
                hashes={k:digest(p) for k,p in paths.items() if p},
                audit_dir=str(resolve(args.audit_dir)) if args.audit_dir else None,
                **{k:str(p) if p else None for k,p in paths.items()})


def has_backing_override(args):
    return any((args.backing_model, args.backing_config, args.backing_index, args.backing_speaker))


def workflow(args, opts, mode):
    from music_cover.vocal_routing import resolve_route
    if mode == 'yingmusic_svc':
        if args.yingmusic_adapter and args.model_path:
            raise ValueError('--yingmusic-adapter 和 --model-path 互斥')
        if any((args.rvc_model, args.rvc_config, args.svc_model, args.svc_config,
                args.no_index, args.index_path, args.speaker, args.backing_config)):
            raise ValueError('YingMusic 不支持 RVC 或 so-vits-svc 配置')
    elif args.yingmusic_reference or args.yingmusic_adapter:
        raise ValueError('YingMusic 参数需要 --backend yingmusic_svc')
    vocal_mode = args.vocal_mode or opts.get('vocal_mode', 'both')
    strategy = args.both_strategy or opts.get('both_strategy', 'joint')
    if args.solo:
        if args.vocal_mode not in (None, 'both') or args.both_strategy == 'separate':
            raise ValueError('--solo 仅兼容总人声统一换声')
        vocal_mode, strategy = 'both', 'joint'
    if vocal_mode != 'both' and args.both_strategy:
        raise ValueError('--both-strategy 仅适用于 --vocal-mode both')
    route = resolve_route(vocal_mode, strategy if vocal_mode == 'both' else 'joint')
    args.solo = route == 'joint'
    if has_backing_override(args) and (mode == 'both' or route not in ('backing', 'separate')):
        raise ValueError('指定伴唱音色时，请选择单一后端及分别换声或仅换伴唱')
    if args.backing_index and (mode != 'rvc' or args.no_index):
        raise ValueError('--backing-index 要求启用 RVC 索引')
    if args.backing_speaker and mode != 'svc':
        raise ValueError('--backing-speaker 只适用于 so-vits-svc')
    if route == 'backing' and args.backing_model and any((
            args.model_path, args.rvc_model, args.svc_model, args.rvc_config,
            args.svc_config, args.speaker, args.index_path, args.yingmusic_adapter)):
        raise ValueError('仅换伴唱时，请只指定一组模型参数')
    value = args.transpose if args.transpose is not None else str(opts.get('transpose', '0'))
    if value == 'auto':
        import yaml
        ref = args.range_reference or opts.get('range_reference')
        if not ref:
            raise ValueError('自动移调需要 --range-reference')
        ref = resolve(ref if args.range_reference else ROOT/ref)
        conf = yaml.safe_load((ROOT/'configs/modules/02_pitch_adaptation.yaml').read_text())
        conf.update(reference_kind='speech' if not args.range_reference else 'unknown', range_references=[])
        pitch = {'requested': value, 'reference': str(ref), 'reference_sha256': digest(ref), 'config': conf}
    else:
        shift = int(value)
        if args.range_reference or not -12 <= shift <= 12:
            raise ValueError('移调范围为 -12 到 12，音域参考仅用于 --transpose auto')
        pitch = {'requested': str(shift), 'applied_semitones': shift}
    return route, pitch


def voice_config(kind, args, defaults, route):
    if not has_backing_override(args):
        return config(kind, args, defaults)
    # A second checkpoint starts with its own companions, never the lead's index or speaker.
    alt = argparse.Namespace(**vars(args))
    if args.backing_model:
        alt.model_path = args.backing_model
        alt.index_path = alt.speaker = alt.yingmusic_adapter = None
        setattr(alt, kind + '_config', None)
    if args.backing_config:
        setattr(alt, kind + '_config', args.backing_config)
    if args.backing_index:
        alt.index_path = args.backing_index
    if args.backing_speaker:
        alt.speaker = args.backing_speaker
    backing = config(kind, alt, defaults)
    if route == 'backing':
        return backing
    return dict(config(kind, args, defaults), backing=backing)


def discover(source, output):
    if not source.is_dir() or source.is_relative_to(output):
        raise ValueError(f'检查输入目录及输出目录是否独立: {source} / {output}')
    files = sorted(p for p in source.rglob('*') if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in EXT and not p.is_relative_to(output)
                   and not any(x.startswith('.') for x in p.relative_to(source).parts))
    if not files:
        raise ValueError('未找到可处理的歌曲')
    songs = [(p, p.relative_to(source).with_suffix('.mp3')) for p in files]
    if len({str(rel).casefold() for _, rel in songs}) != len(songs):
        raise ValueError('同目录存在同名歌曲，输出文件会冲突，请先重命名')
    return songs


def verified_report(job):
    try:
        data = json.loads(Path(job['report']).read_text())
        if (data['status'] == 'ok' and data['signature'] == job['signature']
                and data['mp3_sha256'] == digest(job['dest'])):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def run_worker(name, plan, temp, *extra):
    path = temp/(name+'.json')
    publish(path, plan)
    cmd = [sys.executable, '-u', '-m', 'batch_lm.'+name, str(path), *map(str, extra)]
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def run_batch(a, src, pending, tasks, pitch):
    failed = 0
    with tempfile.TemporaryDirectory(prefix='lm_batch_') as tmp:
        temp = Path(tmp)
        cache = resolve(a.cache_dir) if a.cache_dir else temp/'leads'
        if cache.is_relative_to(src) or (a.audit_dir and resolve(a.audit_dir).is_relative_to(src)):
            raise ValueError('缓存和评估目录请放在输入目录外')
        if a.solo:
            cache = cache/'solo'
        if a.stage != 'convert':
            items = [(p, key) for key, p in pending.items()]
            failed = int(run_worker('separate', items, temp, cache, *(['--solo'] if a.solo else [])) != 0)
        if not tasks:
            return failed
        auto = pitch['requested'] == 'auto'
        if auto:
            request = dict(pitch=pitch, cache=str(cache), keys=list(pending), solo=a.solo, wait=a.wait_seconds)
            if run_worker('autopitch', request, temp):
                return 1
            plans = json.loads((temp/'plans.json').read_text())
        for cfg, jobs in tasks:
            for job in jobs:
                job['pitch'] = plans.get(job['source']) if auto else pitch
            plan = dict(cfg=cfg, jobs=jobs, cache=str(cache), wait=0 if auto else a.wait_seconds)
            failed |= int(run_worker('convert', plan, temp) != 0)
    return failed


def main():
    a = parse()
    if os.environ.get('LM_BATCH_TMPDIR'):
        os.environ['TMPDIR'] = str(resolve(os.environ['LM_BATCH_TMPDIR']))
        tempfile.tempdir = os.environ['TMPDIR']
    opts = json.loads(a.defaults.read_text())
    if a.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    mode = a.backend or opts['backend']
    if mode in ('so-vits-svc','sovits'):
        mode = 'svc'
    if a.model_path and (a.rvc_model or a.svc_model):
        raise ValueError('--model_path 和按后端指定的模型互斥')
    if mode == 'rvc' and any((a.svc_model, a.svc_config, a.speaker)):
        raise ValueError('SVC 模型参数需要 --backend svc 或 both')
    if mode == 'svc' and any((a.rvc_model, a.rvc_config, a.index_path, a.no_index)):
        raise ValueError('RVC 模型参数需要 --backend rvc 或 both')
    if mode == 'both' and a.model_path:
        raise ValueError('双模型请分别指定 --rvc_model 和 --svc_model')
    if mode not in ('both','rvc','svc','yingmusic_svc'):
        raise ValueError('无效的 backend')
    route, pitch = workflow(a, opts, mode)
    if pitch['requested'] != '0' and a.stage != 'separate':
        from music_cover.modules.vocal_separation import check_transposition_tools
        check_transposition_tools()
    print('换声路径', route, '移调', pitch['requested'], '音域参考', pitch.get('reference', '无'))
    src = resolve(a.input_dir or ROOT/opts['input_dir'])
    out = resolve(a.output_dir or ROOT/opts['output_dir'])
    i, n = map(int, a.shard.split('/'))
    if not 1 <= i <= n:
        raise ValueError('无效的 shard')
    files = discover(src,out)[i-1::n]
    sources = {p:digest(p) for p,_ in files}
    pending, tasks, all_jobs = {}, [], []
    if a.stage == 'separate':
        pending = {v:str(k) for k,v in sources.items()}
    else:
        kinds = NAMES if mode == 'both' else (mode,)
        for kind in kinds:
            cfg = voice_config(kind, a, opts, route)
            cfg['route'] = route
            if 'backing' in cfg:
                print('伴唱', cfg['backing']['model'], cfg['backing']['hashes'])
            print(kind,cfg['model'],cfg['hashes'],flush=True)
            jobs = []
            for p,rel in files:
                key = sources[p]
                dest = (out/NAMES[kind] if mode=='both' else out)/rel
                report = dest.parent / '.lm' / (dest.name + '.json')
                if any(p.is_symlink() or not p.resolve().is_relative_to(out) for p in (dest, report)):
                    raise ValueError(f'输出路径存在软链接冲突: {dest}')
                sig = [REVISION, 'mix48k-v2', key, route, pitch, kind,
                       cfg['settings'], cfg['hashes'], cfg['speaker'], cfg.get('backing')]
                signature = hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()
                job = dict(src=str(p), source=key, dest=str(dest), report=str(report),
                           signature=signature, backend=kind)
                all_jobs.append(job)
                if dest.exists() and not a.overwrite:
                    if verified_report(job):
                        print('SKIP',dest)
                        continue
                    raise FileExistsError(f'已有不同版本或未经确认的成品: {dest}，请更换目录或指定 --overwrite')
                pending[key] = str(p)
                jobs.append(job)
            if jobs:
                tasks.append((cfg, jobs))
    print('输入',len(files),'待处理源文件',len(pending),'输出',out)
    if a.dry_run or not pending:
        return 0
    failed = run_batch(a, src, pending, tasks, pitch)
    if a.stage == 'separate':
        return failed
    out.mkdir(parents=True,exist_ok=True)
    target = out/f'conversion_{mode}_{i}of{n}.tsv'
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f,delimiter='\t')
        writer.writerow(['输入','后端','成品','状态','时长秒','解码峰值','对齐','提示','SHA256','换声路径','实际移调半音','伴唱权重'])
        for job in all_jobs:
            r = verified_report(job)
            if not r:
                failed = 1
            writer.writerow([job['src'],job['backend'],job['dest'],'ok' if r else 'failed',
                             r.get('seconds'),r.get('peak'),r.get('alignment'),
                             ','.join(r.get('warnings',[])),r.get('mp3_sha256'), route,
                             (r.get('pitch') or {}).get('applied_semitones'),r.get('backing_model')])
    print('报告',target,'退出状态',failed)
    return failed


if __name__ == '__main__':
    if os.environ.get('LM_BATCH_ENV') != str(ROOT) and not {'--help', '-h'}.intersection(sys.argv[1:]):
        os.environ['LM_BATCH_ENV'] = str(ROOT)
        command = 'source "$LM_BATCH_ENV/scripts/environment.sh"; exec "$LM_BATCH_ENV/envs/base/bin/python" -u "$@"'
        os.execvp('bash', ['bash', '-ec', command, 'batch', str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.exit(main())
