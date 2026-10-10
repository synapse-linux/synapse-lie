# SPDX-License-Identifier: MIT
"""Focused C17 cache policy HOST qualification; no model, remote or GPU execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--san',action='store_true')
args=parser.parse_args()
output=(root/args.output).resolve()
if not output.is_relative_to(root/'evidence'):
    parser.error('Output must be under the persistent worktree evidence directory')
output.mkdir(exist_ok=False)
sources=['CMakeLists.txt','include/lie/cache_policy.h','src/cache_policy.c','tests/test_cache_policy.c',
 'include/lie/memory_gate.h','src/memory_gate.c','tests/test_memory_gate.c','include/lie/cache_storage.h','include/lie/core.h',
 'tools/check-cache-policy-original.py','tools/check-memory-gate-original.py','tools/run-cache-policy-host.py',
 'third_party/tensorfold-v061-path/manifest.json','third_party/tensorfold-v061-path/src/tensorfold/cuda/memory_gate.py',
 'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/multi.py']
hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sources}
commands=[]
configs=[('san','gcc','Debug')] if args.san else [('debug','gcc','Debug'),('release','clang','Release')]
exit_code=0
for name,compiler,kind in configs:
    build=root/'build'/('cache-policy-'+output.name+'-'+name)
    environment=dict(os.environ,LC_ALL='C',CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
    if args.san:
        environment.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    argv=[
     ['cmake','-S',str(root),'-B',str(build),'-DCMAKE_C_COMPILER='+compiler,'-DCMAKE_BUILD_TYPE='+kind,
      '-DLIE_CORE_ONLY=ON','-DLIE_CUDA_KERNELS=OFF','-DBUILD_TESTING=ON','-DLIE_SANITIZERS='+('ON' if args.san else 'OFF')],
     ['cmake','--build',str(build),'--parallel','2','--target','test-cache-policy','test-memory-gate','lie_core'],
     ['ctest','--test-dir',str(build),'--output-on-failure','-R','^(cache-policy|memory-gate)-(owner|original)-cpu$'],
     [str(build/'test-cache-policy'),'--trace'],[str(build/'test-memory-gate'),'--trace'],
    ]
    for index,command in enumerate(argv):
        path=output/(name+'-'+str(index)+'.log')
        with path.open('xb') as log:
            result=subprocess.run(command,cwd=root,env=environment,stdout=log,stderr=subprocess.STDOUT)
        commands.append(dict(configuration=name,argv=command,exit_code=result.returncode,
            output=str(path.relative_to(root)),environment={k:environment.get(k) for k in ('LC_ALL','CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','ASAN_OPTIONS','UBSAN_OPTIONS')}))
        (output/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        if result.returncode:
            exit_code=result.returncode
            break
    if exit_code:break
unchanged=all(hashlib.sha256((root/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
if not unchanged:exit_code=125
proof=dict(exit_code=exit_code,scope=__doc__,source_sha256=hashes,commands=commands,
    sources_unchanged=unchanged,sanitizers=args.san,configurations_completed=len(configs) if not exit_code else None,
    gpu_forward=False,cpu_model_forward=False,global_cuda_allocator_or_slot_integration_accepted=False,
    whole_algorithm_accepted=False,matched_performance=False)
(output/'result.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps({k:v for k,v in proof.items() if k not in ('source_sha256','commands')}))
raise SystemExit(exit_code)
