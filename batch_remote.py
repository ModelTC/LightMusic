#!/usr/bin/env python3
"""Optional macOS/Linux client. The GPU host must already have LightMusic and the batch scripts."""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from batch_lm.separate import digest
from batch_voice_convert import MODEL_PATHS, NAMES, discover, voice_arguments


def main():
    p = argparse.ArgumentParser(description='上传歌曲，在 LightMusic 服务器换声并取回成品')
    p.add_argument('--host', required=True, help='SSH 别名或 user@host')
    p.add_argument('--port', type=int, default=22)
    p.add_argument('--repo', required=True, help='服务器上 LightMusic 的绝对路径')
    p.add_argument('--remote_dir', required=True, help='服务器批次工作区，绝对路径')
    p.add_argument('--input_dir', type=Path, default=Path('originals'))
    p.add_argument('--output_dir', type=Path, default=Path('converted'))
    p.add_argument('--gpu', type=int, default=0)
    voice_arguments(p)
    p.set_defaults(backend='both')
    p.add_argument('--overwrite',action='store_true')
    a = p.parse_args()
    if (not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_@.\-]*', a.host)
            or not 0 < a.port < 65536 or not Path(a.repo).is_absolute()
            or not re.fullmatch(r'/[a-zA-Z0-9_./\-]+', a.remote_dir)):
        p.error('请检查主机、端口和绝对路径，远端工作区路径只用 ASCII 字母数字、点、下划线、短横线和斜杠')
    source, dest = a.input_dir.expanduser().resolve(), a.output_dir.expanduser().resolve()
    files = discover(source, dest)
    manifest = {str(f.relative_to(source)):digest(f) for f,_ in files}
    batch = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:20]
    base = a.remote_dir.rstrip('/')+'/'+batch
    ssh = ['ssh','-p',str(a.port),'-o','ServerAliveInterval=20']
    subprocess.run(ssh + [a.host, 'umask 077; mkdir -p ' + base + '/input'], check=True)

    def transfer(src, dst, names):
        data = b''.join(os.fsencode(str(x))+b'\0' for x in names)
        subprocess.run(['rsync','-rtc','--from0','--files-from=-','-e',shlex.join(ssh),
                        src+'/',dst+'/'],input=data,check=True)
    transfer(str(source),a.host+':'+base+'/input',manifest)
    output = base+'/output/'+a.backend
    params = ['python3','batch_voice_convert.py','--input_dir',base+'/input',
              '--output_dir',output,'--backend',a.backend,'--gpu',str(a.gpu)]
    for key in ('model_path', *MODEL_PATHS, 'yingmusic-reference', 'yingmusic-adapter',
                'index_path', 'speaker', 'vocal-mode', 'both-strategy',
                'transpose', 'range-reference', 'backing-model', 'backing-config', 'backing-index', 'backing-speaker'):
        value = getattr(a,key.replace('-', '_'))
        if value is not None:
            params.extend(['--'+key,str(value)])
    for k in ['no_index','overwrite','solo']:
        if getattr(a,k):
            params.append('--'+k)
    cmd = 'cd '+shlex.quote(a.repo)+' && '+shlex.join(params)
    status = subprocess.run(ssh+[a.host,'umask 077; '+cmd], check=False).returncode
    if status:
        raise SystemExit('服务器任务未全部完成，请检查日志后重跑。已完成项会保留。')
    dirs = NAMES.values() if a.backend=='both' else ['']
    expected = {Path(d)/rel:manifest[str(src.relative_to(source))]
                for src,rel in files for d in dirs}
    reports = {f: f.parent/'.lm'/(f.name+'.json') for f in expected}
    dest.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest,prefix='.receive-') as temp:
        temp = Path(temp)
        transfer(a.host+':'+output,str(temp),reports.values())
        hashes = {}
        for rel, key in expected.items():
            row = json.loads((temp/reports[rel]).read_text())
            if row['source']!=key or row['status']!='ok':
                raise ValueError('源文件校验失败 '+str(rel))
            final = dest/rel
            if not final.resolve().is_relative_to(dest) or final.is_symlink():
                raise ValueError('拒绝写入软链接 '+str(final))
            if final.exists() and digest(final)==row['mp3_sha256']:
                continue
            if final.exists() and not a.overwrite:
                raise FileExistsError(f'{final} 已有不同文件，请更换目录或指定 --overwrite')
            hashes[rel] = row['mp3_sha256']
        if hashes:
            transfer(a.host+':'+output,str(temp),hashes)
        for rel,key in hashes.items():
            if digest(temp/rel)!=key:
                raise IOError('成品校验失败 '+str(rel))
        for rel in hashes:
            (dest/rel).parent.mkdir(parents=True,exist_ok=True)
            (temp/rel).replace(dest/rel)
    print('SHA-256 verified:',len(expected),'MP3',dest)


if __name__=='__main__':
    main()
