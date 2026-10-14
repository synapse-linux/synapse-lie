# SPDX-License-Identifier: MIT
"""Capture the complete native text forward against retained original GPU data."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import struct
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True)
p.add_argument('--attempt',required=True)
p.add_argument('--early-full',action='store_true',help='Capture every row of the first eight HCs and first three DeltaNet stages')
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


def compare(expected,actual):
    left,right=expected.read_bytes(),actual.read_bytes()
    expanded=a.early_full and actual.name.startswith(tuple(f'hc-{i:03d}-' for i in range(2,8)))
    if expanded:
        if len(right)!=64*len(left):raise RuntimeError('Expanded early HC capture shape differs')
        right=right[-len(left):]
    if len(left)!=len(right):return {'expected_bytes':len(left),'actual_bytes':len(right),'same_shape':False,'exact':False}
    width=2 if expected.suffix=='.bf16' else 4
    exact=sum(left[i:i+width]==right[i:i+width] for i in range(0,len(left),width))
    result={'bytes':len(left),'elements':len(left)//width,'same_shape':True,'exact_elements':exact,'exact':left==right}
    if expanded:result.update(captured_rows=64,compared_rows=1,selection='last-row')
    if left!=right:
        if width==2:
            decode=lambda data:[struct.unpack('<f',struct.pack('<I',v[0]<<16))[0] for v in struct.iter_unpack('<H',data)]
        else:decode=lambda data:[v[0] for v in struct.iter_unpack('<f',data)]
        x,y=decode(left),decode(right)
        if all(math.isfinite(v) for v in x+y):
            diffs=[abs(xx-yy) for xx,yy in zip(x,y)]
            result.update(max_abs=max(diffs),rms=math.sqrt(math.fsum(d*d for d in diffs)/len(diffs)))
        else:result['nonfinite']=True
    return result


o=module('native_forward_observer',CAP/'tools/spark-run.py')
r=module('native_forward_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Complete native48-layer,64-token prefill with read-only GPU activation observers against retained historical original GPU capture; no CPU model forward, v0.6.1 whole-model parity or performance qualification',
        'exit_code':125,'errors':[],'arms':[]}
record['early_full_hc']=8 if a.early_full else 2
record['early_full_gdn']=3 if a.early_full else 1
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
    if len(files)!=1070:raise RuntimeError('Unexpected original activation count')
    for name,digest in files.items():
        if hashlib.sha256((PRIOR/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Original GPU capture changed: '+name)
    record['original_capture_files_verified']=len(files)
    for name in ('prose.tokens','original-header.json','original.json'):
        data=(PRIOR/name).read_bytes();(OUT/name).write_bytes(data)
        record[name+'_sha256']=hashlib.sha256(data).hexdigest()
    if len((OUT/'prose.tokens').read_text().split())!=64:raise RuntimeError('Physical prompt changed')
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(CAP),str(CAP),False),(str(PRIOR),str(PRIOR),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(BUILD),str(BUILD),True),(str(OUT),str(OUT),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    b=BUILD/'release'
    commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
              ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-forward-capture','synapse-lie-bench']]
    body='import json,subprocess,sys\ncommands='+repr(commands)+'\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
    proof=OUT/'build';proof.mkdir()
    code=r.run(ROOT,CAP,proof,['python3','-B','-c',body],mounts=mounts,env=env,gpu=False,budget_mib=4096,timeout=1800,lease_fd=fd)
    record['arms'].append({'name':'build','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('Native forward build failed')
    destination=OUT/'native-activations';destination.mkdir()
    env['LIE_ACTIVATIONS_DIR']=str(destination)
    if a.early_full:env['LIE_CAPTURE_EARLY_FULL']='1'
    argv=[str(b/'test-cuda-forward-capture'),'--model',str(MODEL),'--tokens',str(OUT/'prose.tokens'),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048','--output-tokens','1','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--temperature','1','--top-k','20','--top-p','.95','--seed','1234','--sampling','host']
    proof=OUT/'native';proof.mkdir()
    code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
    record['arms'].append({'name':'native','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('Native forward capture failed')
    rows=[json.loads(line) for line in (proof/'command.log').read_text().splitlines() if line.startswith('{')]
    counts=[row for row in rows if row.get('event')=='capture_counts']
    if counts!=[{'event':'capture_counts','hc':97,'ple':1,'gdn':36,'position':64,'vocab':248320}]:raise RuntimeError('Native observer stage counts differ')
    record['counts']=counts[0]
    record['capture_comparison']={}
    for name in files:
        actual=destination/Path(name).name
        if not actual.is_file():raise RuntimeError('Missing native activation: '+str(actual))
        record['capture_comparison'][actual.name]=compare(PRIOR/name,actual)
    record['all_fields_exact']=all(x['exact'] for x in record['capture_comparison'].values())
    save('activation-comparison.json',record['capture_comparison'])
    native_files={str(q.relative_to(OUT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in destination.glob('*') if q.is_file()}
    if len(native_files)!=1394:raise RuntimeError('Unexpected native activation count')
    save('activation-manifest.json',native_files)
    record['native_activation_files']=len(native_files)
    record['exact_fields']=sum(x['exact'] for x in record['capture_comparison'].values())
    record['compared_fields']=len(files)
    field_order=('h','pss','normed','norm_sums','down','act','act_sums','inject','up','mixed','mix_sums')
    hc_fields=[name for name in record['capture_comparison'] if name.startswith('hc-')]
    hc_fields.sort(key=lambda name:(int(name.split('-')[1]),field_order.index(name.split('-',2)[2].rsplit('.',1)[0])))
    record['first_nonexact_hc']=next((name for name in hc_fields if not record['capture_comparison'][name]['exact']),None)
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
brief={key:value for key,value in record.items() if key not in ('capture_comparison',)}
print(json.dumps(brief),flush=True);raise SystemExit(record['exit_code'])
