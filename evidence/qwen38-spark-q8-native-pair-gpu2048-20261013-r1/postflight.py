#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Failure-aware independent retirement of the owned dense Q8 numeric window."""
import fcntl, importlib.util, json, os, subprocess, time
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
run='qwen38-spark-q8-native-pair-gpu2048-20261013-r1'
base=root/'capsules/qwen38-ds4-native-projections-20261013-r1'
spec=importlib.util.spec_from_file_location('spark_observer',base/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
lease=root/'coordination/gpu.lock'
model=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')
results=[]
for name in ('build-window','numeric-window','model-window'):
    p=root/'evidence'/run/name/'result.json'
    if p.exists():
        item=json.loads(p.read_text())
        if not item.get('container_removed') or not item.get('container'):
            raise RuntimeError('Owned container not retired: '+name)
        results.append(item)
scans=[]
for _ in range(2):
    live=[p for result in results for p in result.get('owned_processes',[]) if
          (now:=o.identity(p['pid'])) and now['start_ticks']==p['start_ticks']]
    containers=[result['container'] for result in results if
        subprocess.run(['docker','inspect',result['container']],
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0]
    apps=o.query(['nvidia-smi','--query-compute-apps=pid',
        '--format=csv,noheader,nounits']).strip()
    s=model.stat();identity=[s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    with os.fdopen(os.open(lease,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW),'rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=o.check_lease(f.fileno(),lease)
    scans.append({'time_ns':time.time_ns(),'owned_live':live,'containers_remaining':containers,
                  'compute_clients':apps,'model_stat':identity,'lease':lock})
    if live or containers or apps or identity!=[
        66306,34742053,147207127040,1789830972390000000,1789969692273704384] or \
       [lock['device'],lock['inode']]!=[66306,35395086]:
        raise RuntimeError('Independent dense Q8 closure failed')
    time.sleep(1)
print(json.dumps({'schema':'synapse-lie.ds4-q8-model-independent-closure.v1',
                  'owned_containers_checked':len(results),'scans':scans,'release_confirmed':True}))
