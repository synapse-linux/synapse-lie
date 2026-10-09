# SPDX-License-Identifier: MIT
"""Launch the actual five-stream C1 State/logit comparison on dedicated .158."""

from pathlib import Path
import argparse
import base64
import hashlib
import json
import re
import shlex
import subprocess

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--attempt',required=True,help='Unique attempt label, for example r2')
parser.add_argument('--prompt-tokens',type=int,choices=(8192,65536),default=8192,
                    help='Pinned physical prompt; 64K reuses the verified C1 model build')
args=parser.parse_args()
if not re.fullmatch(r'r[1-9][0-9]*',args.attempt):
    parser.error('attempt must match r[1-9][0-9]*')
root=Path(__file__).resolve().parents[2]
controller=(Path(__file__).parent/'collective-state-logits-controller.py').read_text()
runtime=[p for d in ('src','include','kernels') for p in (root/d).rglob('*') if p.is_file()]
runtime.extend(root/name for name in ('CMakeLists.txt','tools/cuda-bench.c',
               'tools/cuda-bench-original.h','tools/cuda-bench-collective.h'))
current={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in runtime}
old={'CMakeLists.txt':'cfdb34382efaad830577ed164857059d4c8dfec33f33fb36de04059639a93eec',
     'src/cuda_qwen_collective.c':'bd21cff321e9374bb1fdb58f7abcc96f9148350e609d8eced139200292255ed8',
     'tools/cuda-bench.c':'577e8019f9d343db35c68c2bf67516f85844ff0c9b7dd5863dfbc6576072c1a0',
     'tools/cuda-bench-original.h':'912c264bd0f0eb1d2ae388968337cc150d74276a1497c7af053b2844de3339b9',
     'tools/cuda-bench-collective.h':'be595fd0bafd1316dda52a73a9b62a3d5128462244f9fd37ea66f933e127d15a'}
if len(current)!=732 or not set(old)<=set(current):
    raise RuntimeError('Current source inventory differs from read-only preflight')
if args.prompt_tokens==65536:
    prior=root/'evidence/mlx-collective-state-logits-8k-r1/collection/raw/compiled-source-manifest.json'
    compiled=json.loads(prior.read_text())
    if any(compiled.get(name)!=sha for name,sha in current.items()):
        raise RuntimeError('Current local engine source differs from the qualified C1 build')
baseline=dict(current,**old)
overlay={name:base64.b64encode((root/name).read_bytes()).decode() for name in old}
source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
payload={'attempt':args.attempt,'prompt_tokens':args.prompt_tokens,
         'source_commit':source_commit,
         'engine_source_commit':'31fbb3754379563a72f3f36440b215d3a59fa050',
         'remote_baseline':baseline,'overlay':overlay,
         'overlay_sha256':{name:current[name] for name in old},
         'observer_c':(root/'tests/cuda_collective_state_logits_capture.c').read_text(),
         'original_capture_py':(Path(__file__).parent/'capture-original-collective-state-logits.py').read_text()}
payload['observer_sha256']=hashlib.sha256(payload['observer_c'].encode()).hexdigest()
payload['original_capture_sha256']=hashlib.sha256(payload['original_capture_py'].encode()).hexdigest()
output=root/'evidence'/('mlx-collective-state-logits-'+str(args.prompt_tokens//1024)+'k-'+args.attempt)
output.mkdir(exist_ok=False)
(output/'source-transport.json').write_text(json.dumps({'source_commit':source_commit,
    'controller_sha256':hashlib.sha256(controller.encode()).hexdigest(),
    'prompt_tokens':args.prompt_tokens,'engine_source_commit':payload['engine_source_commit'],
    'overlay_sha256':payload['overlay_sha256'],
    'remote_baseline_sha256':hashlib.sha256(json.dumps(baseline,sort_keys=True).encode()).hexdigest(),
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
