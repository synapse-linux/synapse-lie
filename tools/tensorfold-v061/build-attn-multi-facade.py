# SPDX-License-Identifier: MIT
"""Link a private diagnostic facade to the actual unchanged candidate CUDA archives."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
for key in ('source', 'capsule', 'archives', 'output'):
    p.add_argument('--'+key, required=True, type=Path)
a = p.parse_args(); a.output.mkdir(exist_ok=False); commands = []


def run(argv):
    r = subprocess.run(argv, cwd=a.output)
    commands.append(dict(argv=argv, exit_code=r.returncode))
    (a.output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    if r.returncode:
        raise SystemExit(r.returncode)


sources = ['row_tables', 'cuda_attn_multi_contract', 'cuda_attn_multi', 'cuda_attn_prep_contract',
           'cuda_attention_contract', 'cuda_qsa_score_contract', 'cuda_qsa_contract']
objects = []
for name in sources:
    obj = a.output/(name+'.o'); objects.append(obj)
    run(['cc', '-std=c17', '-O3', '-DNDEBUG', '-fPIC', '-fno-common', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
         '-I'+str(a.source/'include'), '-c', str(a.source/'src'/(name+'.c')), '-o', str(obj)])
obj = a.output/'abi.o'; objects.append(obj)
run(['cc', '-std=c17', '-O3', '-fPIC', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
     '-I'+str(a.source/'include'), '-c', str(a.capsule/'tests/cuda_attn_multi_abi.c'), '-o', str(obj)])
obj = a.output/'trace.o'; objects.append(obj)
run(['cc', '-std=c17', '-O3', '-fPIC', '-Wall', '-Wextra', '-Wpedantic', '-Werror',
     '-isystem', '/usr/local/cuda/include', '-c', str(a.capsule/'tests/cuda_attn_multi_trace.c'), '-o', str(obj)])
archives = [a.archives/('lib'+s+'.a') for s in ('lie_cuda_attn_prep', 'lie_cuda_qsa', 'lie_cuda_attention')]
original = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in archives}
run(['nvcc', '--shared', '--cudart=shared', *map(str, objects), *map(str, archives),
     '-L/usr/local/cuda/lib64/stubs', '-lcuda',
     '-Xlinker', '-Bsymbolic', '-Xlinker', '--no-undefined', '-lm', '-o', str(a.output/'libattn-multi-diagnostic.so')])
if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != h for path, h in original.items()):
    raise RuntimeError('Candidate numerical archives changed')
report = dict(exit_code=0, numerical_recompilation=False, candidate_archives_sha256=original,
    artifacts_sha256={'libattn-multi-diagnostic.so': hashlib.sha256((a.output/'libattn-multi-diagnostic.so').read_bytes()).hexdigest()},
    source_sha256={str(a.source/'src'/(n+'.c')): hashlib.sha256((a.source/'src'/(n+'.c')).read_bytes()).hexdigest() for n in sources})
(a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report), flush=True)
