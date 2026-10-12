#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only independent Spark SP03 closure audit after the lease owner exits."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
cap=root/'capsules/80e201d11a5274ce'
spec=importlib.util.spec_from_file_location('spark_run',cap/'tools/spark-run.py')
observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)
lease=root/'coordination/gpu.lock'
model=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')
owned=[]
for run,arms in [('r1',['build-window']),
                 ('r2',['build-window','operator-window','model-window']),
                 ('r3',['model-window']),
                 ('r4',['raw-window','packed-window'])]:
    run_id='qwen38-sp03-packed-iq2-20261013-'+run
    for arm in arms:
        result=json.loads((root/'evidence'/run_id/arm/'result.json').read_text())
        if not result.get('container_removed') or not result.get('container'):
            raise RuntimeError('unclosed '+run_id+'/'+arm)
        owned.append(result)

scans=[]
for _ in range(2):
    live=[p for result in owned for p in result.get('owned_processes',[]) if
          (now:=observer.identity(p['pid'])) and now['start_ticks']==p['start_ticks']]
    containers=[result['container'] for result in owned if
        subprocess.run(['docker','inspect',result['container']],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0]
    apps=observer.query(['nvidia-smi','--query-compute-apps=pid',
        '--format=csv,noheader,nounits']).strip()
    st=model.stat()
    identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
    with os.fdopen(os.open(lease,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW),'rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=observer.check_lease(f.fileno(),lease)
    scans.append({'time_ns':time.time_ns(),'owned_live':live,
                  'containers_remaining':containers,'compute_clients':apps,
                  'model_stat':identity,'lease':lock})
    if live or containers or apps or identity!=(66306,34742053,147207127040,
        1789830972390000000,1789969692273704384) or \
       (lock['device'],lock['inode'])!=(66306,35395086):
        raise RuntimeError('SP03 postflight not closed')
    time.sleep(1)
print(json.dumps({'schema':'synapse-lie.sp03-independent-closure.v1',
    'owned_containers_checked':len(owned),'scans':scans,'release_confirmed':True}))
