# SPDX-License-Identifier: MIT
"""Read exact installed CUDA RNG headers; no GPU initialization or model access."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
for name in ('capsule','attempt'):p.add_argument('--'+name,required=True)
a=p.parse_args()
for value in (a.capsule,a.attempt):
    if not value or value in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):p.error('Expected one owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-hc-tiled-loader-r2/source';CAP=ROOT/'capsules'/a.capsule
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v
o=module('hc_rng_observer',SOURCE/'tools/spark-run.py');r=module('hc_rng_runner',SOURCE/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Read-only installed package source inspection; no GPU/model run or numerical acceptance'}
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    for root in (CAP,SOURCE):
        m=json.loads((root/'source-manifest.json').read_text())
        for name,h in m.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Qualified source changed')
    code="""import hashlib,importlib.util,importlib.metadata,json
from pathlib import Path
spec=importlib.util.find_spec('torch');root=Path(spec.origin).parent
files={}
for name in ('include/ATen/native/cuda/DistributionTemplates.h','include/ATen/core/DistributionsHelper.h',
             'include/ATen/cuda/PhiloxCudaState.h','include/ATen/cuda/detail/PhiloxCudaStateRaw.cuh',
             'include/ATen/cuda/CUDAGeneratorImpl.h','include/ATen/native/cuda/Loops.cuh',
             'include/ATen/core/TransformationHelper.h','version.py','LICENSE'):
 p=root/name
 if not p.is_file():files[name]={'exists':False};continue
 raw=p.read_bytes();assert len(raw)<1024*1024
 files[name]={'exists':True,'sha256':hashlib.sha256(raw).hexdigest(),'text':raw.decode()}
dist=importlib.metadata.distribution('torch')
licenses={}
for name in ('LICENSE','licenses/LICENSE','LICENSE.txt','licenses/LICENSE.txt'):
 text=dist.read_text(name)
 if text is not None:
  raw=text.encode();assert len(raw)<1024*1024
  licenses[name]={'sha256':hashlib.sha256(raw).hexdigest(),'text':text}
print(json.dumps({'package_root':str(root),'version':dist.version,'files':files,'licenses':licenses,
                 'torch_imported':False,'gpu_initialized':False}),flush=True)
"""
    arm=OUT/'installed-headers';arm.mkdir()
    result=r.run(ROOT,SOURCE,arm,['python3','-B','-c',code],mounts=[(str(OUT),str(OUT),True)],env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':''},gpu=False,budget_mib=512,timeout=120,lease_fd=fd)
    record['arm_exit_code']=result
    if result:raise RuntimeError('Installed header inspection failed')
    record['exit_code']=0
except BaseException as e:record['errors'].append({'type':type(e).__name__,'message':str(e)})
finally:
    record['ended_ns']=time.time_ns();(OUT/'result.json').write_text(json.dumps(record,indent=2)+'\n');os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
