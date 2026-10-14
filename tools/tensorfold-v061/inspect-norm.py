# SPDX-License-Identifier: MIT
"""Inspect existing HC machine instructions in owned CPU-only containers."""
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
BUILD=ROOT/'builds/native-norm-order-r1/release'
OLD=ROOT/'cache/tensorfold-path-r1/triton/YF2SWMDSQFUTEAIFCMVP7BAPEDFPGT2RC7AO7HWUKZQYHS6H4YHQ'
MODERN=ROOT/'cache/tensorfold-v061-baseline-r1/triton/IK32XPXAM7QVRIZ4JGYLUGBFPAZFJW4HJQE2B753OLTW357I5TWQ'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('norm_inspection_observer',CAP/'tools/spark-run.py')
r=module('norm_inspection_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Existing original/native HC artifact inspection only; CPU-only containers, no GPU initialization, build, model forward or performance evidence',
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
    if json.loads((ROOT/'evidence/native-norm-order-r1/result.json').read_text())['exit_code']:raise RuntimeError('Native diagnostic did not complete')
    record['artifacts']={}
    artifacts=[BUILD/'liblie_cuda_hc.a',OLD/'_hc_normed.cubin',MODERN/'_hc_normed.cubin',OLD/'_hc_normed.ptx',MODERN/'_hc_normed.ptx']
    for path in artifacts:record['artifacts'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    if record['artifacts'][str(OLD/'_hc_normed.ptx')]!='cd55b1ea06cbe1efad810781d8f36d6186f2f05448a3ddafcc133bf7119b677f':raise RuntimeError('Original legacy PTX changed')
    if record['artifacts'][str(MODERN/'_hc_normed.ptx')]!='fffd5867b60f2307e0e718ee95ded302f31f5ca88d7b1289e01a964adce337bf':raise RuntimeError('Original modern PTX changed')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid'] or o.reference_processes():raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(path),str(path),False) for path in (CAP,BUILD,OLD,MODERN)]+[(str(OUT),str(OUT),True)]
    for name,flag,path in (('native-ptx','--dump-ptx',artifacts[0]),('native-sass','--dump-sass',artifacts[0]),('original-sass','--dump-sass',artifacts[1]),('modern-sass','--dump-sass',artifacts[2])):
        proof=OUT/name;proof.mkdir()
        code=r.run(ROOT,CAP,proof,['cuobjdump',flag,str(path)],mounts=mounts,env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'},gpu=False,budget_mib=1024,timeout=300,lease_fd=fd)
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Artifact inspection failed: '+name)
    if any(hashlib.sha256(path.read_bytes()).hexdigest()!=record['artifacts'][str(path)] for path in artifacts):raise RuntimeError('Inspected artifact changed')
    record['artifacts_unchanged']=True;record['exit_code']=0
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
