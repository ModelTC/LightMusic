"""Backend-scoped model/runtime identities and preflight requirements."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from ..runtime import CUDA_DEFAULT_GPU, PROBE_TIMEOUT
from .macos import ENVIRONMENTS as MAC_ENVIRONMENTS, lock_path, vendor_root, yue_source

ENVIRONMENTS = {'vevo2': 'base', 'soulx_singer_svc': 'base', 'yingmusic_svc': 'base', 'lead_duo': 'base', 'fish_diffusion': 'base', 'rvc': 'base', 'so_vits_svc': 'base', 'sheetsage': 'sheetsage2', 'yue': 'base', 'separator': 'base',
                'seed_vc': 'base', 'rmvpe': 'base', 'review_stems': 'separator',
                'midi': 'separator', 'analysis': 'separator', 'package': 'separator', 'voice_metrics': 'base'}
# Existing stage callers also use these environment names for unrelated operations.
# Route these operations through the same resolver as preflight.
EXECUTION_BACKENDS = {'convert_vevo2': 'vevo2', 'convert_soulx': 'soulx_singer_svc', 'convert_yingmusic': 'yingmusic_svc', 'lead': 'lead_duo', 'separate': 'separator', 'pitch': 'rmvpe', 'cover': 'yue',
                      'convert': 'seed_vc', 'convert_candidates': 'voice_metrics',
                      'evaluate_voice': 'voice_metrics', 'svc_metrics': 'voice_metrics'}
MPS_EXECUTION_BACKENDS = {**EXECUTION_BACKENDS, 'transcribe': 'sheetsage', 'transcribe_final': 'sheetsage',
                          'review_stems': 'review_stems', 'review_midi': 'midi', 'review_package': 'package',
                          'evaluate': 'analysis', 'validate_delivery': 'analysis'}
BASE_LOCKS = {'vevo2': 'seed-vc-base.installed.txt', 'soulx_singer_svc': 'seed-vc-base.installed.txt', 'yingmusic_svc': 'seed-vc-base.installed.txt', 'lead_duo': 'pitch-base.installed.txt', 'fish_diffusion': 'fish-diffusion-base.installed.txt', 'rvc': 'rvc-base.installed.txt', 'so_vits_svc': 'svc-base.installed.txt',
              'separator': 'pitch-base.installed.txt', 'rmvpe': 'pitch-base.installed.txt',
              'yue': 'yue-base.installed.txt', 'seed_vc': 'seed-vc-base.installed.txt',
              'voice_metrics': 'seed-vc-base.installed.txt'}
MODEL_GROUPS = {
    'sheetsage': ('generation_models.lock.json', ('SheetSage2', 'MERT-v2-FullSong')),
    'yue': ('generation_models.lock.json', ('YuE2-3B', 'YuE2-Vae')),
    'seed_vc': ('voice_models.lock.json', ('Seed-VC', 'BigVGAN', 'Whisper-small', 'RMVPE', 'CAMPPlus')),
    'rmvpe': ('voice_models.lock.json', ('RMVPE',)),
}


MPS_ENVIRONMENTS = {'sheetsage': 'sheetsage2', 'yue': 'yue2', 'separator': 'separator',
                    'seed_vc': 'seed-vc', 'rmvpe': 'seed-vc', 'lead_duo': 'separator',
                    'analysis': 'review', 'package': 'review', 'midi': 'review',
                    'review_stems': 'review', 'voice_metrics': 'voice-metrics', 'yingmusic_svc': 'seed-vc'}


def backend_environment(root, request):
    env = os.environ.copy()
    paths = [str(root / 'src')]
    if request.get('device', 'cuda') == 'mps':
        paths.insert(0, str(yue_source(root)))
        env.pop('CUDA_VISIBLE_DEVICES', None)
        env['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    else:
        gpu = request.get('gpu')
        env['CUDA_VISIBLE_DEVICES'] = str(CUDA_DEFAULT_GPU if gpu is None else gpu)
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env.update({'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                'HF_HOME': str(root / 'cache/huggingface'), 'HF_HUB_DOWNLOAD_TIMEOUT': '180',
                'HF_HUB_ETAG_TIMEOUT': '60', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1',
                'USE_TF': '0', 'USE_FLAX': '0', 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1',
                'PYTHONPATH': os.pathsep.join(paths)})
    return env


def environment_for(backend, device):
    if device == 'mps':
        if backend not in MPS_ENVIRONMENTS:
            raise ValueError(f'{backend} does not support MPS')
        return MPS_ENVIRONMENTS[backend]
    return ENVIRONMENTS[backend]


def python_for(root, backend, device='cuda'):
    """Resolve one backend interpreter consistently for preflight and execution."""
    name = environment_for(backend, device)
    environment = Path(MAC_ENVIRONMENTS.get(name, name) if device == 'mps' else name)
    prefix = environment if environment.is_absolute() else Path(root) / 'envs' / environment
    return prefix / 'bin/python'


def execution_python(root, environment, operation, device="cuda"):
    """Keep stage execution and preflight aligned without moving other backends."""
    backends = MPS_EXECUTION_BACKENDS if device == 'mps' else EXECUTION_BACKENDS
    if operation in backends and not (operation == 'validate_delivery' and environment == 'control'):
        return python_for(root, backends[operation], device)
    prefix = Path(environment)
    if not prefix.is_absolute():
        prefix = Path(root) / 'envs' / prefix
    return prefix / 'bin/python'


def resource_data(root, backend):
    """Only the selected model entries; editing another model's lock does not invalidate this stage."""
    root = Path(root)
    if backend == 'vevo2':
        return json.loads((root / 'configs/vevo2_assets.lock.json').read_text())
    if backend == 'soulx_singer_svc':
        return json.loads((root / 'configs/soulx_singer_svc_assets.lock.json').read_text())
    if backend == 'yingmusic_svc':
        return json.loads((root / 'configs/yingmusic_svc_assets.lock.json').read_text())
    if backend == 'lead_duo':
        return json.loads((root / 'configs/lead_duo.lock.json').read_text())
    if backend == 'fish_diffusion':
        return json.loads((root / 'configs/fish_diffusion_assets.lock.json').read_text())
    if backend == 'rvc':
        return json.loads((root / 'configs/rvc_assets.lock.json').read_text())
    if backend == 'so_vits_svc':
        return json.loads((root / 'configs/so_vits_svc_assets.lock.json').read_text())
    if backend == 'voice_metrics':
        data = json.loads((root / 'configs/voice_training_assets.lock.json').read_text())
        pitch = json.loads((root / 'configs/voice_models.lock.json').read_text())['RMVPE']
        return {'assets': [x for x in data['assets'] if x['scope'] == 'evaluation'], 'RMVPE': pitch}
    if backend in MODEL_GROUPS:
        name, keys = MODEL_GROUPS[backend]
        data = json.loads((root / 'configs' / name).read_text())
        return {key: data[key] for key in keys}
    if backend == 'separator':
        return json.loads((root / 'configs/separation_model.lock.json').read_text())
    if backend in {'review_stems', 'midi'}:
        data = json.loads((root / 'configs/review_models.lock.json').read_text())
        prefix = 'models/review/basic_pitch' if backend == 'midi' else 'models/review/demucs/'
        return {'assets': [a for a in data['assets'] if a['path'].startswith(prefix)]}
    return {}


def upstream_code(root, backend, device='cuda'):
    """Hash Python source used by this backend, including its compatibility changes."""
    root = Path(root)
    prefixes = {
        'vevo2': ('third_party/Amphion',),
        'soulx_singer_svc': ('third_party/SoulX-Singer/soulxsinger', 'third_party/SoulX-Singer/preprocess/tools'),
        'yingmusic_svc': ('third_party/YingMusic-SVC',),
        'fish_diffusion': ('third_party/fish-diffusion/fish_diffusion',),
        'rvc': ('third_party/rvc/infer', 'third_party/rvc/tools', 'third_party/rvc/train'),
        'so_vits_svc': ('third_party/so-vits-svc',),
        'sheetsage': ('models/SheetSage2', 'models/MERT-v2-FullSong'),
        'yue': ('models/YuE2-3B', 'models/YuE2-Vae', 'third_party/YuE'),
        'seed_vc': ('third_party/seed-vc',), 'rmvpe': ('third_party/seed-vc/modules',),
        'voice_metrics': ('third_party/seed-vc/modules',),
    }.get(backend, ())
    sources = {prefix: vendor_root(root, device) if prefix.startswith(('third_party/YuE', 'third_party/seed-vc', 'third_party/YingMusic-SVC')) else root
               for prefix in prefixes}
    files = [(base, p) for prefix, base in sources.items() for p in (base / prefix).rglob('*.py')
             if '__pycache__' not in p.parts and not p.name.startswith('._')
             and not (backend in {'rmvpe', 'voice_metrics'} and p.name == 'lora.py')]
    checksums = {}
    for base, path in sorted(files):
        with path.open('rb') as source:
            checksums[str(path.relative_to(base))] = hashlib.file_digest(source, 'sha256').hexdigest()
    return checksums


def check_mps_torch(root, name, actual):
    with lock_path(root, name).open() as lock:
        expected = next((line.split()[0].removeprefix('torch==') for line in lock if line.startswith('torch==')), None)
    if expected is None:
        raise ValueError(f'{name} macOS lock has no torch pin')
    if actual != expected:
        raise ValueError(f'{name} has torch {actual or "missing"}, expected {expected}. Run scripts/setup/macos.sh.')


def signature(root, backends, device="cuda", *, environment=None):
    from ..audio import sha256

    root = Path(root)
    result = {}
    runtimes = {}
    for backend in sorted(set(backends)):
        env = environment_for(backend, device)
        freeze = (lock_path(root, env) if device == 'mps' else
                  root / 'configs' / BASE_LOCKS.get(backend, env + '.installed.txt'))
        entry = {'models': resource_data(root, backend), 'environment': env,
                 'installed_lock_sha256': sha256(freeze)}
        if device == 'mps':
            if env not in runtimes:
                command = [str(python_for(root, backend, device)), '-c',
                           'import json; from music_cover.runtime import runtime_identity; print(json.dumps(runtime_identity()))']
                try:
                    output = subprocess.check_output(command, cwd=root, env=environment, text=True, timeout=PROBE_TIMEOUT)
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError(f'{env} runtime identity probe timed out') from error
                identity = json.loads(output)
                check_mps_torch(root, env, identity['packages'].get('torch'))
                runtimes[env] = identity
            entry.update(device=device, runtime=runtimes[env])
        if backend == 'seed_vc':
            entry['config_sha256'] = sha256(root / 'configs/seed_svc.local.yml')
        if backend == 'voice_metrics':
            entry['additional_requirements_sha256'] = sha256(root / 'configs/requirements-voice-adaptation.txt')
        entry['upstream_code'] = upstream_code(root, backend, device)
        if backend == 'vevo2':
            entry['runtime_manifest_sha256'] = sha256(root / 'third_party/vevo2_runtime/runtime_manifest.json')
        result[backend] = entry
    return result


def requirements(root, backend, device="cuda"):
    root = Path(root)
    required = [python_for(root, backend, device)]
    if device == 'mps' and backend in {'rmvpe', 'voice_metrics'}:
        required.append(vendor_root(root, device) / 'third_party/seed-vc/modules/rmvpe.py')
    if backend in {'yingmusic_svc', 'soulx_singer_svc', 'vevo2'}:
        lock = resource_data(root, backend)
        required += [root / a['path'] for a in lock['assets'] + lock['source']['files']]
    if device == 'mps' and backend == 'yingmusic_svc':
        required.append(vendor_root(root, device) / 'third_party/YingMusic-SVC/my_inference.py')
    if backend == 'vevo2':
        required += [root / 'third_party/vevo2_runtime/runtime_manifest.json']
    if backend == 'lead_duo':
        required += [root / a['path'] for a in resource_data(root, backend)['assets']]
    if backend == 'fish_diffusion':
        required += [root / a['path'] for a in resource_data(root, backend)['assets'] if a.get('scope') != 'training']
        required += [root / 'third_party/fish-diffusion/fish_diffusion/archs/diffsinger/diffsinger.py']
    if backend == 'rvc':
        required += [root / a['path'] for a in resource_data(root, backend)['assets'] if a.get('scope') != 'training']
        required += [root / 'third_party/rvc/infer/module/models.py']
    if backend == 'so_vits_svc':
        required += [root / a['path'] for a in resource_data(root, backend)['assets'] if a.get('scope') != 'training']
        required += [root / 'third_party/so-vits-svc/models.py']
    if backend == 'voice_metrics':
        required += [root / a['path'] for a in resource_data(root, backend)['assets']]
        required += [root / 'models/RMVPE/rmvpe.pt']
    if backend in MODEL_GROUPS:
        _, groups = MODEL_GROUPS[backend]
        names = {'SheetSage2': 'model.safetensors', 'MERT-v2-FullSong': 'model.safetensors',
                 'YuE2-3B': 'model.safetensors', 'YuE2-Vae': 'model.safetensors',
                 'Seed-VC': 'DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth',
                 'RMVPE': 'rmvpe.pt', 'CAMPPlus': 'campplus_cn_common.bin'}
        required += [root / 'models' / name / names[name] for name in groups if name in names]
        if backend == 'seed_vc':
            required += [vendor_root(root, device) / 'third_party/seed-vc/inference.py', root / 'configs/seed_svc.local.yml']
    elif backend == 'separator':
        required += [root / 'models/separation/model_bs_roformer_ep_317_sdr_12.9755.ckpt']
    elif backend in {'review_stems', 'midi'}:
        required += [root / a['path'] for a in resource_data(root, backend)['assets']]
    return required


def preflight(root, backends=(), mp3=False, device="cuda", *, environment=None):
    missing = [str(p) for b in sorted(set(backends)) for p in requirements(root, b, device) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Selected modules need these files:\n' + '\n'.join(missing))
    path = environment.get('PATH', os.defpath) if environment is not None else None
    if not shutil.which('ffmpeg', path=path):
        raise RuntimeError('ffmpeg is not available; source scripts/environment.sh before running')
    if not shutil.which('ffprobe', path=path):
        raise RuntimeError('ffprobe is not available; add the FFmpeg binary directory to PATH')
    if mp3:
        result = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], check=True, capture_output=True,
                                text=True, timeout=30, env=environment)
        if 'libmp3lame' not in result.stdout:
            raise RuntimeError('ffmpeg must support libmp3lame')
    environments = {}
    gpu_environments = set()
    for backend in sorted(set(backends)):
        name = environment_for(backend, device)
        key = name if device == 'mps' else backend
        if device == 'mps' and backend not in {'analysis', 'package', 'midi', 'voice_metrics'}:
            gpu_environments.add(key)
        imports = environments.setdefault(key, (python_for(root, backend, device), {}))[1]
        imports.update(dict.fromkeys(IMPORTS[backend]))
        if device == 'mps' and backend == 'yingmusic_svc':
            imports.pop('torchaudio.sox_effects', None)
    for name, (interpreter, imports) in environments.items():
        code = 'import importlib; ' + '; '.join(f'importlib.import_module({module!r})' for module in imports)
        if name == 'vevo2':
            code = 'from music_cover.backends.vevo2_compat import preflight; preflight()'
        options = {'env': environment}
        if name in gpu_environments:
            code += ('; import torch; import json; from music_cover.runtime import probe; '
                     'probe("mps"); print(json.dumps(torch.__version__))')
            options['cwd'] = root
        try:
            result = subprocess.run([str(interpreter), '-c', code], capture_output=True, text=True,
                                    timeout=PROBE_TIMEOUT, **options)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f'{name} environment preflight timed out') from error
        if result.returncode:
            raise RuntimeError(f'{name} environment preflight failed:\n{result.stderr[-2000:]}')
        if name in gpu_environments:
            check_mps_torch(Path(root), name, json.loads(result.stdout.splitlines()[-1]))
    if 'vevo2' in backends:
        from ..vevo2 import check_assets as check_vevo2_assets
        check_vevo2_assets(root)
    if 'soulx_singer_svc' in backends:
        from ..soulx import check_assets as check_soulx_assets
        check_soulx_assets(root)
    if 'yingmusic_svc' in backends:
        from ..yingmusic import check_assets as check_yingmusic_assets
        check_yingmusic_assets(root)
    if 'fish_diffusion' in backends:
        from ..fish import check_assets as check_fish_assets
        check_fish_assets(root)
    if 'so_vits_svc' in backends:
        from ..svc import check_assets
        check_assets(root)
    if 'rvc' in backends:
        from ..rvc import check_assets as check_rvc_assets
        check_rvc_assets(root)
    from ..audio import sha256

    for b in set(backends) & {'midi', 'review_stems', 'lead_duo'}:
        for item in resource_data(root, b)['assets']:
            p = Path(root) / item['path']
            if p.stat().st_size != item['bytes'] or sha256(p) != item['sha256']:
                raise RuntimeError(f'Model checksum mismatch: {p}')


IMPORTS = {
    'vevo2': ['torch', 'soundfile'],
    'soulx_singer_svc': ['torch', 'torchaudio', 'numpy', 'librosa', 'soundfile', 'omegaconf', 'accelerate', 'transformers.models.llama.modeling_llama', 'transformers.models.whisper.modeling_whisper'],
    'yingmusic_svc': ['torch', 'torchaudio', 'librosa', 'yaml', 'munch', 'dac.nn.quantize', 'transformers.models.whisper.modeling_whisper', 'torchaudio.sox_effects'],
    'lead_duo': ['torch', 'soundfile', 'yaml', 'numpy', 'einops', 'beartype', 'rotary_embedding_torch'],
    'fish_diffusion': ['torch', 'torchaudio', 'pytorch_lightning', 'mmengine', 'parselmouth', 'loralib', 'wandb', 'transformers.models.hubert.modeling_hubert'],
    'rvc': ['torch', 'torchaudio', 'transformers.models.hubert.modeling_hubert', 'librosa', 'soundfile', 'faiss'],
    'so_vits_svc': ['torch', 'torchaudio', 'transformers.models.hubert.modeling_hubert', 'librosa', 'soundfile', 'faiss'],
    'sheetsage': ['torch', 'transformers'],
    'yue': ['yue2.pipeline', 'yue2.modeling_yue2', 'yue2.modeling_vae'],
    'separator': ['audio_separator.separator'],
    'seed_vc': ['torch', 'torchaudio', 'librosa', 'yaml', 'munch', 'dac.nn.quantize', 'transformers.models.whisper.modeling_whisper'],
    'rmvpe': ['torch', 'librosa'], 'review_stems': ['demucs.pretrained'],
    'midi': ['basic_pitch.inference', 'onnxruntime', 'mido', 'pretty_midi'],
    'analysis': ['librosa'], 'package': ['mido', 'pretty_midi', 'soundfile'],
    'voice_metrics': ['speechbrain', 'librosa', 'soundfile'],
}
