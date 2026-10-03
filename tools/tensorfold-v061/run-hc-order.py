# SPDX-License-Identifier: MIT
"""Qualify native HC arithmetic order under the dedicated persistent .158 lease."""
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
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;BUILD.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/native-forward-diagnostic-r2'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('hc_order_observer',CAP/'tools/spark-run.py')
r=module('hc_order_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Native HC operators and first original-weight HC on retained original GPU activations; no CPU model forward, full-model numerical or performance qualification',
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
    previous=json.loads((PRIOR/'result.json').read_text())
    if previous['exit_code']:raise RuntimeError('Original GPU capture did not complete')
    record['retained_native_capture_failure']=previous['retained_native_failure']
    files=json.loads((PRIOR/'activation-manifest.json').read_text())
    record['capture_files_verified']={}
    for name in ('h.bf16','pss.f32','normed.bf16','norm_sums.f32','down.bf16','act.bf16','act_sums.f32','inject.bf16','up.bf16','mixed.bf16','mix_sums.f32'):
        name='original-activations/hc-000-'+name
        actual=hashlib.sha256((PRIOR/name).read_bytes()).hexdigest()
        if actual!=files[name]:raise RuntimeError('Original GPU capture changed: '+name)
        record['capture_files_verified'][name]=actual
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(CAP),str(CAP),False),(str(PRIOR),str(PRIOR),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(BUILD),str(BUILD),True),(str(OUT),str(OUT),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    b=BUILD/'release'
    commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
              ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-hc','test-cuda-hc-capture']]
    body='import json,subprocess,sys\ncommands='+repr(commands)+'\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
    cases=[('build',['python3','-B','-c',body],False)]
    cases += [('writeback-'+str(rows)+'-'+geometry,[str(b/'test-cuda-hc'),'writeback',str(rows),geometry],True)
              for rows,geometry in ((1,'model'),(7,'small'),(33,'wide'),(129,'model'),(257,'small'),(2048,'model'))]
    cases += [('hc-decode',[str(b/'test-cuda-hc'),'decode','1','model'],True),
              ('hc-prefill',[str(b/'test-cuda-hc'),'prefill','33','model'],True)]
    destination=OUT/'native-activations';destination.mkdir()
    capture=[str(b/'test-cuda-hc-capture'),str(PRIOR/'original-activations'),str(destination),str(MODEL)]
    cases += [('first-hc',capture,True),
              ('memcheck',['compute-sanitizer','--tool','memcheck','--error-exitcode','99',str(b/'test-cuda-hc'),'decode','1','model'],True),
              ('initcheck',['compute-sanitizer','--tool','initcheck','--error-exitcode','99',str(b/'test-cuda-hc'),'writeback','7','small'],True),
              ('racecheck',['compute-sanitizer','--tool','racecheck','--error-exitcode','99',str(b/'test-cuda-hc'),'writeback','7','small'],True)]
    for name,argv,gpu in cases:
        proof=OUT/name;proof.mkdir()
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=gpu,budget_mib=4096,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Native HC qualification failed: '+name)
    record['capture_comparison']={}
    for name in record['capture_files_verified']:
        actual=hashlib.sha256((destination/Path(name).name).read_bytes()).hexdigest()
        record['capture_comparison'][Path(name).name]={'actual_sha256':actual,'expected_sha256':files[name],'exact':actual==files[name]}
    if not record['capture_comparison']['hc-000-pss.f32']['exact']:raise RuntimeError('First original HC partial sums differ')
    record['all_first_hc_fields_exact']=all(v['exact'] for v in record['capture_comparison'].values())
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
