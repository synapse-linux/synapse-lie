# SPDX-License-Identifier: MIT
"""Focused shared C17 window/lifetime qualification on the dedicated .158 host."""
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
        'scope':'CPU-only shared confirmed-window and lifetime fixtures; no numerical model or GPU evidence',
        'exit_code':125,'errors':[],'arms':[]}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    manifest=json.loads((CAP/'source-manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((CAP/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
    record['source_files_verified']=len(manifest)
    original=json.loads((BASE/'source-manifest.json').read_text())
    for name,digest in original.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Original source capsule changed: '+name)
    record['original_source_files_verified']=len(original)
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1',
         'UBSAN_OPTIONS':'halt_on_error=1'}
    for mode,kind,sanitize in [('debug','Debug','OFF'),('asan','Debug','ON'),('release','Release','OFF')]:
        b=BUILD/mode
        commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TENSORFOLD_PATH=ON',
                   '-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE='+kind,'-DLIE_SANITIZERS='+sanitize,
                   '-DLIE_TENSORFOLD_SOURCE_ROOT='+str(BASE)],
                  ['cmake','--build',str(b),'--parallel','2','--target','test-round','test-flow','test-generation','test-tensorfold-path','synapse-lie-bench','lie_round_bridge'],
                  ['ctest','--test-dir',str(b),'--output-on-failure','-R','^(reactive-round-cpu|reactive-flow|reactive-generation-cpu|tensorfold-path-(owner|cli|metadata)-cpu|tensorfold-reactive-adapter-cpu|spark-fan-thermal-cpu)$']]
        body=('import json,subprocess,sys\ncommands='+repr(commands)+
              '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        proof=OUT/mode;proof.mkdir()
        code=r.run(ROOT,CAP,proof,['python3','-B','-c',body],
                   mounts=[(str(CAP),str(CAP),False),(str(BASE),str(BASE),False),(str(OUT),str(OUT),True),(str(BUILD),str(BUILD),True)],
                   env=env,budget_mib=4096,timeout=1800,lease_fd=fd)
        record['arms'].append({'name':mode,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Focused CPU qualification failed: '+mode)
    record['binary_sha256']=hashlib.sha256((BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest()
    record['bridge_sha256']=hashlib.sha256((BUILD/'release/liblie_round_bridge.so').read_bytes()).hexdigest()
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
