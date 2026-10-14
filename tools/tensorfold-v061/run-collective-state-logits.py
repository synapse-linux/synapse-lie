# SPDX-License-Identifier: MIT
"""Launch the actual five-stream C1 State/logit comparison on dedicated .158."""

from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import re
import shlex
import subprocess
import tarfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--attempt',required=True,help='Unique attempt label, for example r2')
parser.add_argument('--prompt-tokens',type=int,choices=(8192,65536),default=8192,
                    help='Pinned physical prompt; each attempt builds the transmitted current source')
args=parser.parse_args()
if not re.fullmatch(r'r[1-9][0-9]*',args.attempt):
    parser.error('attempt must match r[1-9][0-9]*')
root=Path(__file__).resolve().parents[2]
controller=(Path(__file__).parent/'collective-state-logits-controller.py').read_text()
source_files=[]
for directory in ('cmake','src','include','kernels','tools'):
    source_files.extend(p for p in (root/directory).rglob('*') if p.is_file() and not p.is_symlink())
source_files.append(root/'CMakeLists.txt')
source_files.extend(p for p in (root/'third_party/cpython-f6650f9ad7-json-float').rglob('*')
                    if p.is_file() and not p.is_symlink())
source_files=sorted(set(source_files),key=lambda p:str(p.relative_to(root)))
if not source_files or len(source_files)>4096:
    raise RuntimeError('Current source inventory is outside the bounded diagnostic limit')
manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
archive_buffer=io.BytesIO()
with tarfile.open(fileobj=archive_buffer,mode='w:gz') as archive:
    for path in source_files:
        raw=path.read_bytes()
        if len(raw)>8*1024*1024:
            raise RuntimeError('Current source file exceeds the bounded archive limit: '+str(path))
        member=tarfile.TarInfo(str(path.relative_to(root)))
        member.size=len(raw);member.mode=0o644;member.mtime=0
        archive.addfile(member,io.BytesIO(raw))
source_archive=archive_buffer.getvalue()
if len(source_archive)>24*1024*1024:
    raise RuntimeError('Current source archive exceeds the bounded transport limit')
source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
payload={'attempt':args.attempt,'prompt_tokens':args.prompt_tokens,
         'source_commit':source_commit,
         'source_manifest':manifest,
         'source_manifest_sha256':hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
         'source_archive':base64.b64encode(source_archive).decode(),
         'source_archive_sha256':hashlib.sha256(source_archive).hexdigest(),
         'observer_c':(root/'tests/cuda_collective_state_logits_capture.c').read_text(),
         'original_capture_py':(Path(__file__).parent/'capture-original-collective-state-logits.py').read_text()}
payload['observer_sha256']=hashlib.sha256(payload['observer_c'].encode()).hexdigest()
payload['original_capture_sha256']=hashlib.sha256(payload['original_capture_py'].encode()).hexdigest()
output=root/'evidence'/('mlx-collective-state-logits-'+str(args.prompt_tokens//1024)+'k-'+args.attempt)
output.mkdir(exist_ok=False)
(output/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
(output/'source-transport.json').write_text(json.dumps({'source_commit':source_commit,
    'controller_sha256':hashlib.sha256(controller.encode()).hexdigest(),
    'prompt_tokens':args.prompt_tokens,
    'source_files':len(manifest),'source_manifest_sha256':payload['source_manifest_sha256'],
    'source_archive_bytes':len(source_archive),'source_archive_sha256':payload['source_archive_sha256'],
    'observer_sha256':payload['observer_sha256'],
    'original_capture_sha256':payload['original_capture_sha256']},indent=2)+'\n')
command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10',
         '-o','ConnectionAttempts=1','paperboy@192.168.5.158',
         'python3 -B -u -c '+shlex.quote(controller)]
with (output/'controller.log').open('x') as log:
    process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True)
    process.stdin.write(json.dumps(payload))
    process.stdin.close()
    for line in process.stdout:
        log.write(line)
        log.flush()
        print(line,end='',flush=True)
    status=process.wait()
(output/'transport-result.json').write_text(json.dumps({'exit_code':status,
    'controller_sha256':hashlib.sha256(controller.encode()).hexdigest(),
    'source_commit':source_commit},indent=2)+'\n')
raise SystemExit(status)
