"""Artifact-driven stage execution, scoped caching and atomic publication."""
from __future__ import annotations
import contextlib
import datetime as dt
import fcntl
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .audio import sha256, inspect_audio
from .common.io import identity, write_json, artifact_paths
from .common.paths import ROOT, RunPaths
from .common import resources
from .modules import load_modules, active_ids
from .runtime import DEVICE_OPERATIONS, cuda_environment, memory_budget

SCHEMA_VERSION = 2
CONTRACT_VERSION = 1


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()


class DependencyError(RuntimeError):
    pass


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


class Pipeline:
    def __init__(self, run, request, config=None, *, root=ROOT, modules=None, invocation=None):
        self.root, self.run, self.request = Path(root).resolve(), Path(run).resolve(), request
        self.modules = {m.ID: m for m in (modules if modules is not None else load_modules())}
        self.config = {key: {**m.DEFAULTS, **(config or {}).get(key, {})} for key, m in self.modules.items()}
        for key, module in self.modules.items():
            unknown = set(self.config[key]) - set(module.DEFAULTS)
            if unknown: raise ValueError(f'Unknown settings for {key}: {sorted(unknown)}')
            if self.config[key].get('timeout_seconds', 10800) <= 0: raise ValueError('timeout_seconds must be positive')
            module.params(request, self.config[key])
        self.run.mkdir(parents=True, exist_ok=True)
        self.lock = (self.run / '.lock').open('a+')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state_path = self.run / 'stage_state.json'
            self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {'schema_version': SCHEMA_VERSION, 'stages': {}}
            if self.state.get('schema_version') != SCHEMA_VERSION:
                raise ValueError('This is a legacy v0.1 run. Its files are preserved; choose a new --run directory for modular execution.')
            self.paths = RunPaths(self.root, self.run, self.state)
            self.state = self.paths.restore_state()
            self.saved_request = self.paths.request(request, portable=True)
            self.request = self.paths.request(request)
            voice_config = self.config.get('05_voice_conversion', {})
            if voice_config.get('voice_profile'):
                voice_config['voice_profile'] = self.paths.project_relative(voice_config['voice_profile'])
        except BaseException:
            self.lock.close()
            raise
        self.invocation = invocation or sys.argv
        self.resolved = {}
        self.events = []
        self.runtime_cache = {}
        self.environment = cuda_environment(request.get('gpu'))
        self.environment.update({'OMP_NUM_THREADS': '4',
            'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'HF_HOME': str(self.root / 'cache/huggingface'),
            'HF_HUB_DOWNLOAD_TIMEOUT': '180', 'HF_HUB_ETAG_TIMEOUT': '60', 'TOKENIZERS_PARALLELISM': 'false',
            'PYTHONUNBUFFERED': '1', 'USE_TF': '0', 'USE_FLAX': '0', 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1',
            'PYTHONPATH': str(self.root / 'src') + os.pathsep + self.environment.get('PYTHONPATH', '')})
        if request.get('device') == 'mps':
            from .common.macos import vendor_root
            yue_source = vendor_root(self.root, 'mps') / 'third_party/YuE/src'
            self.environment['PYTHONPATH'] = str(yue_source) + os.pathsep + self.environment['PYTHONPATH']
            self.environment.pop('CUDA_VISIBLE_DEVICES', None)
            self.environment['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
        self.current = None

    def close(self): self.lock.close()
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()

    def save_state(self):
        write_json(self.state_path, self.paths.portable_state(self.state))

    def output(self, stage, role):
        return self.resolved[stage][role]

    def all_outputs(self, stage, prefix=''):
        return {prefix + key: path for key, path in self.resolved[stage].items()}

    def runtime(self, module):
        backends = tuple(sorted(module.backends(self.request, self.config[module.ID])))
        if backends not in self.runtime_cache:
            self.runtime_cache[backends] = resources.signature(
                self.root, backends, self.request.get("device", "cuda"), environment=self.environment)
        return self.runtime_cache[backends]

    def fingerprint(self, module, inputs, params):
        files = [Path(module.__file__), self.root / 'src/music_cover/common/io.py']
        files += [self.root / 'src/music_cover' / name for name in getattr(module, 'CODE', ())]
        # The score parser is shared by pitch adaptation and YuE's score duration check.
        if 'pitch.py' in getattr(module, 'CODE', ()):
            helper = self.root / 'third_party/YuE/skills/yue2-music/scripts/abc_tools.py'
            if helper.is_file(): files.append(helper)
        # Module imports can preserve mount aliases; identify actual source files.
        files = [p.resolve() for p in files]
        code = {str(p.relative_to(self.root)) if p.is_relative_to(self.root) else str(p): sha256(p) for p in files}
        runtime = dict(self.runtime(module))
        if runtime and self.request.get('device') == 'mps':
            runtime['adapter_sha256'] = {name: sha256(self.root / 'src/music_cover' / name)
                                         for name in ('runtime.py', 'backends/cli.py')}
            runtime['memory_budget_gib'] = (params['memory_budget_gib'] if 'yue' in runtime
                                            else memory_budget(self.request.get('memory_budget_gib'), 'mps'))
        control_lock = self.root / 'configs/control.installed.txt'
        if platform.system() == 'Darwin' and (self.root / 'configs/macos/control.txt').exists():
            control_lock = self.root / 'configs/macos/control.txt'
        runtime['control_installed_sha256'] = sha256(control_lock) if control_lock.is_file() else None
        input_records = {}
        for role, path in inputs.items():
            path = Path(path).resolve()
            if not path.is_file(): raise FileNotFoundError(f'Missing input {role}: {path}')
            item = {'path': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size}
            for stage, record in self.state['stages'].items():
                for producer_role, output in record.get('outputs', {}).items():
                    if output['path'] == str(path):
                        item.update(producer_stage=stage, producer_role=producer_role, producer_attempt=record['attempt'],
                                    timeline=output.get('timeline'), contract_version=record.get('contract_version'))
                        break
            input_records[role] = item
        value = {'contract_version': getattr(module, 'CONTRACT_VERSION', CONTRACT_VERSION), 'stage': module.ID,
                 'inputs': {key: value['sha256'] for key, value in input_records.items()},
                 'params': params, 'code': code, 'runtime': runtime}
        declared = getattr(module, 'TIMELINE', {})
        timelines = {role: timeline.format(arrangement=self.request.get('arrangement', 'generated'))
                     for role, timeline in declared.items()}
        if timelines != declared:
            value['timelines'] = timelines
        return identity(value), input_records, value

    def cached(self, name, fingerprint):
        record = self.state['stages'].get(name, {})
        if record.get('status') != 'succeeded': return None
        try:
            if record.get('fingerprint') != fingerprint:
                # Read-only compatibility for older manifests with alias-spelled
                # code keys. Verify their original digest before normalization;
                # every input, setting, runtime and code digest must still match.
                previous = json.loads((Path(record['attempt']) / 'config.json').read_text())['provenance']
                if identity(previous) != record.get('fingerprint'): return None
                normalized = {}
                for key, digest in previous['code'].items():
                    p = self.paths.resolve(key)
                    key = str(p.relative_to(self.root)) if p.is_relative_to(self.root) else str(p)
                    if key in normalized and normalized[key] != digest: return None
                    normalized[key] = digest
                previous['code'] = normalized
                if identity(previous) != fingerprint: return None
            marker = Path(record['attempt']) / 'outputs.json'
            if sha256(marker) != record['outputs_manifest_sha256']: return None
            manifest = json.loads(marker.read_text())
            if manifest['fingerprint'] != record['fingerprint'] or manifest['status'] != 'succeeded': return None
            outputs = record['outputs']
            if not outputs: return None
            for item in outputs.values():
                path = Path(item['path'])
                if not path.is_file() or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']: return None
            return {key: Path(value['path']) for key, value in outputs.items()}
        except (OSError, ValueError, KeyError):
            return None

    def execute(self, env, operation, output, *arguments):
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        interpreter = resources.execution_python(self.root, env, operation, self.request.get("device", "cuda"))
        environment = str(interpreter.parent.parent) if operation in resources.EXECUTION_BACKENDS else env
        command = [str(interpreter), '-m', 'music_cover.backends.cli', operation,
                   '--output', str(output), *map(str, arguments)]
        device = self.request.get('device', 'cuda')
        uses_device = operation in DEVICE_OPERATIONS
        if uses_device:
            command.extend(['--device', device])
            if device == 'mps' and operation != 'cover' and self.request.get('memory_budget_gib') is not None:
                command.extend(['--memory-budget-gib', str(self.request['memory_budget_gib'])])
        attempt, log_path, commands, params = self.current
        commands['backend_commands'].append({'argv': command, 'cwd': str(self.root), 'environment': environment,
                                             'gpu': self.request.get('gpu', '0'), 'started_at': now()})
        write_json(attempt / 'command.json', commands)
        print(f'[backend] {operation} ({environment}); log: {log_path}', flush=True)
        with log_path.open('a') as log:
            process = subprocess.run(command, cwd=self.root, env=self.environment, stdout=log,
                                     stderr=subprocess.STDOUT, timeout=params.get('timeout_seconds', 10800))
        commands['backend_commands'][-1].update(returncode=process.returncode, finished_at=now())
        runtime = output / f'runtime-{operation}.json'
        if uses_device and device == 'mps' and process.returncode == 0 and runtime.is_file():
            commands['backend_commands'][-1]['runtime'] = json.loads(runtime.read_text())
        write_json(attempt / 'command.json', commands)
        if process.returncode:
            tail = log_path.read_text(errors='replace')[-4500:]
            raise RuntimeError(f'{operation} failed ({process.returncode}); {log_path}\n{tail}')

    def process(self, name, selected, force=False):
        if name in self.resolved: return self.resolved[name]
        module = self.modules[name]
        for dependency in module.requires(self.request): self.process(dependency, selected, force)
        inputs = module.inputs(self)
        params = module.params(self.request, self.config[name])
        fingerprint, input_records, provenance = self.fingerprint(module, inputs, params)
        cached = self.cached(name, fingerprint)
        if cached and not (force and name in selected):
            self.resolved[name] = cached
            self.events.append({'stage': name, 'action': 'reused', 'attempt': self.state['stages'][name]['attempt']})
            print(f'[reuse] {name}', flush=True)
            return cached
        if name not in selected:
            raise DependencyError(f'{name} is missing, changed or corrupt. Run it first, or use --from {name}. No later stage was allowed to consume it.')
        resources.preflight(self.root, module.backends(self.request, self.config[name]), mp3=name == '06_mix',
                            device=self.request.get('device', 'cuda'), environment=self.environment)
        base = self.run / 'stages' / name
        base.mkdir(parents=True, exist_ok=True)
        numbers = [int(p.name[8:]) for p in base.glob('attempt_*') if p.name[8:].isdigit()]
        attempt = base / f'attempt_{max(numbers, default=0) + 1:03d}'
        output = attempt / 'artifacts'
        output.mkdir(parents=True)
        record = {'status': 'running', 'stage': name, 'contract_version': getattr(module, 'CONTRACT_VERSION', CONTRACT_VERSION),
                  'fingerprint': fingerprint, 'attempt': str(attempt), 'params': params, 'started_at': now()}
        self.state['stages'][name] = record
        self.save_state()
        portable_inputs = {key: {**item, 'path': self.paths.project_relative(item['path'])}
                           for key, item in input_records.items()}
        for item in portable_inputs.values():
            if item.get('producer_attempt'):
                item['producer_attempt'] = self.paths.project_relative(item['producer_attempt'])
        write_json(attempt / 'inputs.json', {'contract_version': getattr(module, 'CONTRACT_VERSION', CONTRACT_VERSION),
                   'path_base': 'project', 'artifacts': portable_inputs})
        write_json(attempt / 'config.json', {'stage': name, 'parameters': params, 'provenance': provenance})
        commands = {'invocation': self.invocation, 'backend_commands': [], 'cwd': str(self.root),
                    'python': sys.executable, 'prefix': sys.prefix}
        write_json(attempt / 'command.json', commands)
        log_path = attempt / 'process.log'
        log_path.touch()
        self.current = (attempt, log_path, commands, params)
        start = time.monotonic()
        print(f'[run] {name} -> {attempt}', flush=True)
        try:
            with log_path.open('a') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                paths = module.run(self, output, inputs, params)
            if not paths: raise RuntimeError(f'{name} returned no artifacts')
            # Everything emitted by the backend is tracked, not just the primary WAV.
            known = {Path(p).resolve() for p in paths.values()}
            paths.update({'file:' + key: path for key, path in artifact_paths(output).items() if path.resolve() not in known})
            records, portable = {}, {}
            timelines = provenance.get('timelines', getattr(module, 'TIMELINE', {}))
            for role, path in paths.items():
                path = Path(path).resolve()
                if not path.is_relative_to(output.resolve()): raise ValueError(f'Output outside attempt: {path}')
                if not path.is_file() or not path.stat().st_size: raise RuntimeError(f'Missing stage artifact: {path}')
                timeline = timelines.get(role, timelines.get('*'))
                metadata = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path),
                            'media_kind': path.suffix.lstrip('.'), 'timeline': timeline}
                if path.suffix.lower() in {'.wav', '.mp3', '.flac'}:
                    metadata['audio'] = inspect_audio(path)
                    metadata['time_origin_seconds'] = 0.0
                elif path.suffix == '.json':
                    json.loads(path.read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f'Non-finite JSON: {path}')))
                records[role] = metadata
                portable[role] = {**metadata, 'path': str(path.relative_to(attempt))}
            write_json(attempt / 'checks.json', {'status': 'passed', 'files_checked': len(records),
                        'checks': ['nonempty', 'sha256', 'json_finite', 'audio_finite'],
                        'subjective_quality': 'requires_human_review'})
            write_json(attempt / 'outputs.json', {'contract_version': getattr(module, 'CONTRACT_VERSION', CONTRACT_VERSION), 'stage': name,
                        'status': 'succeeded', 'fingerprint': fingerprint, 'artifacts': portable})
            record.update(status='succeeded', outputs=records, wall_seconds=time.monotonic() - start, finished_at=now(),
                          outputs_manifest_sha256=sha256(attempt / 'outputs.json'))
            portable_record = self.paths.portable_state({'stages': {name: record}})['stages'][name]
            write_json(attempt / 'result.json', {**portable_record, 'path_base': 'run'})
            self.resolved[name] = {key: Path(item['path']) for key, item in records.items()}
            self.events.append({'stage': name, 'action': 'executed', 'attempt': str(attempt), 'wall_seconds': record['wall_seconds']})
        except BaseException as error:
            record.update(status='failed', error=str(error), wall_seconds=time.monotonic() - start, finished_at=now())
            portable_record = self.paths.portable_state({'stages': {name: record}})['stages'][name]
            write_json(attempt / 'failure.json', {**portable_record, 'path_base': 'run'})
            write_json(attempt / 'checks.json', {'status': 'failed', 'error': str(error)})
            raise
        finally:
            self.current = None
            self.save_state()
        print(f"[done] {name}: {record['wall_seconds']:.1f}s", flush=True)
        return self.resolved[name]

    def publish(self):
        artifact_dir = Path(self.state['stages']['11_delivery']['attempt']) / 'artifacts'
        destination = self.run / 'deliverables'
        temporary = self.run / ('.delivery_' + uuid.uuid4().hex)
        previous = None
        try:
            # A physical delivery keeps the H100 project independent of directory links.
            # Complete the copy before moving a previous published version.
            shutil.copytree(artifact_dir, temporary, symlinks=False)
            if destination.exists() or destination.is_symlink():
                history = self.run / 'deliverables_history'
                history.mkdir(exist_ok=True)
                previous = history / (dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
                if destination.is_symlink():
                    shutil.copytree(destination.resolve(strict=True), previous, symlinks=False)
                    destination.unlink()
                else:
                    destination.rename(previous)
            try:
                temporary.replace(destination)
            except BaseException:
                if previous is not None:
                    previous.rename(destination)
                raise
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        reviews = self.run / 'reviews'
        reviews.mkdir(exist_ok=True)
        template = destination / 'review/review_scores.csv'
        if template.is_file() and not (reviews / 'review_scores.csv').exists():
            text = template.read_text(encoding='utf-8-sig').replace('../final.wav', '../deliverables/final.wav')
            text = text.replace(',audio/', ',../deliverables/review/audio/').replace(',midi/', ',../deliverables/review/midi/')
            (reviews / 'review_scores.csv').write_text(text, encoding='utf-8-sig')
        if not (reviews / 'README.txt').exists():
            (reviews / 'README.txt').write_text('请在此填写人工评审；各 attempt/artifacts 保持不变。每轮评审请另存带评审人及日期的文件。\n')

    def run_all(self, selected=None, force=False):
        selected = list(selected) if selected is not None else [s for s in active_ids(self.request) if s in self.modules]
        self.state.pop('error', None)
        self.state['active_stages'] = active_ids(self.request)
        self.state.update(status='running', request=self.saved_request, selected_stages=selected, delivery_status='pending', updated_at=now())
        write_json(self.run / 'request.json', self.saved_request)
        write_json(self.run / 'config.resolved.json', {'request': self.saved_request, 'modules': self.config})
        self.save_state()
        try:
            for name in selected: self.process(name, set(selected), force)
            if '11_delivery' in selected:
                self.publish()
                self.state.update(status='completed', delivery_status='current', subjective_quality='requires_listening')
            else:
                self.state['status'] = 'partial'
            self.state['last_execution'] = self.events
        except BaseException as error:
            self.state.update(status='failed', error=str(error), last_execution=self.events)
            raise
        finally:
            self.state['updated_at'] = now()
            self.save_state()
            saved_state = self.paths.portable_state(self.state)
            write_json(self.run / 'manifest.json', saved_state)
            write_json(self.run / 'executions' / (dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6] + '.json'),
                       {'status': self.state['status'], 'path_base': 'run', 'request': self.saved_request,
                        'selected': selected, 'events': saved_state['last_execution'],
                        'error': self.state.get('error'), 'invocation': self.invocation})
        print(f"RESULTS ({self.state['status']}): {self.run}", flush=True)
