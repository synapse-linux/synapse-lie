# SPDX-License-Identifier: MIT
"""Qualify C17 QMM dispatch, reactive contracts and guarded GPU layers on dedicated .158."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True)
p.add_argument('--attempt',required=True)
a=p.parse_args()
for name in (a.capsule,a.attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules/801f56ba21ff5eba'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;BUILD.mkdir(exist_ok=False)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('round_core_observer',CAP/'tools/spark-run.py')
r=module('round_core_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'C17 original-graph QMM dispatch and reactive CPU contracts, GPU guards and synthetic QMM sanitizers; no full-model quality or performance claim',
        'exit_code':125,'errors':[],'arms':[],'build_subdir':'cuda'}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    manifest=json.loads((CAP/'source-manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((CAP/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
    record['source_files_verified']=len(manifest)
    ancestor=ROOT/'capsules/40a0ef04e4f8f47d'
    prior=json.loads((ancestor/'source-manifest.json').read_text())
    for name,digest in prior.items():
        if hashlib.sha256((ancestor/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Prior source changed: '+name)
    runtime=[name for name in prior if name.startswith(('src/','include/','kernels/')) or name in ('CMakeLists.txt','tools/cuda-bench.c')]
    changed=[name for name in runtime if manifest.get(name)!=prior[name]]
    if changed!=['src/cuda_qmm_contract.c']:raise RuntimeError('Unexpected production changes: '+repr(changed))
    record['production_changes']=changed
    record['production_runtime_files']=len(runtime)
    record['production_files_unchanged']=len(runtime)-len(changed)
    record['reactive_runtime_preserved']=True
    original=json.loads((BASE/'source-manifest.json').read_text())
    for name,digest in original.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Original source capsule changed: '+name)
    record['original_source_files_verified']=len(original)
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1',
         'UBSAN_OPTIONS':'halt_on_error=1'}
    for mode,kind,sanitize in [('debug','Debug','OFF'),('asan','Debug','ON'),('release','Release','OFF')]:
        b=BUILD/mode
        commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark',
                   '-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE='+kind,'-DLIE_SANITIZERS='+sanitize,
                   '-DLIE_CUDA_KERNELS=OFF'],
                  ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-qmm-contract','test-linear-layer','test-attn-layer','test-qwen-graph-owner','test-moe','test-expert4','test-round','test-flow','test-generation'],
                  ['ctest','--test-dir',str(b),'--output-on-failure','-R','^(cuda-qmm-contract-cpu|linear-layer-contract-cpu|attn-layer-contract-cpu|qwen-graph-owner-cpu|moe-contract-cpu|expert4-synthetic|reactive-round-cpu|reactive-flow|reactive-generation-cpu)$']]
        body=('import json,subprocess,sys\ncommands='+repr(commands)+
              '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        proof=OUT/mode;proof.mkdir()
        code=r.run(ROOT,CAP,proof,['python3','-B','-c',body],
                   mounts=[(str(CAP),str(CAP),False),(str(BASE),str(BASE),False),(str(OUT),str(OUT),True),(str(BUILD),str(BUILD),True)],
                   env=env,budget_mib=4096,timeout=1800,lease_fd=fd)
        record['arms'].append({'name':mode,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Focused CPU qualification failed: '+mode)
    b=BUILD/'cuda'
    commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
              ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-qmm','test-cuda-layer-guards','test-cuda-forward-capture','synapse-lie-bench']]
    body=('import json,subprocess,sys\ncommands='+repr(commands)+
          '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
    for name,argv,gpu in [('cuda-build',['python3','-B','-c',body],False),
                          ('qmm',[str(b/'test-cuda-qmm')],True),
                          ('qmm-memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',str(b/'test-cuda-qmm')],True),
                          ('qmm-initcheck',['compute-sanitizer','--tool','initcheck','--error-exitcode','99',str(b/'test-cuda-qmm')],True),
                          ('guards',[str(b/'test-cuda-layer-guards')],True),
                          ('guards-memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',str(b/'test-cuda-layer-guards')],True),
                          ('guards-initcheck',['compute-sanitizer','--tool','initcheck','--error-exitcode','99',str(b/'test-cuda-layer-guards')],True)]:
        proof=OUT/name;proof.mkdir()
        code=r.run(ROOT,CAP,proof,argv,mounts=[(str(CAP),str(CAP),False),(str(OUT),str(OUT),True),(str(BUILD),str(BUILD),True)],
                   env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'},gpu=gpu,budget_mib=8192,timeout=1800,lease_fd=fd,
                   thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('QMM/layer GPU qualification failed: '+name)
    record['artifacts_sha256']={name:hashlib.sha256((b/name).read_bytes()).hexdigest() for name in ('synapse-lie-bench','test-cuda-forward-capture','test-cuda-layer-guards','test-cuda-qmm')}
    record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canonical=lambda mounts:sorted(json.dumps(m,sort_keys=True,separators=(',',':')) for m in mounts)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
        record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
