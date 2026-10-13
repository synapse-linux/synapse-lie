#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent two-scan closure for the owned current-Q2 profile window."""
import fcntl, importlib.util, json, os, subprocess, time
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
run='qwen38-ds4-corrected-profile2048-20261013-r1'
cap=root/'capsules/qwen38-ds4-native-prefill-20261013-r2'
spec=importlib.util.spec_from_file_location('spark_observer',cap/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
lease=root/'coordination/gpu.lock'
model=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')
result=json.loads((root/'evidence'/run/'model-window/result.json').read_text())
if not result.get('container_removed') or not result.get('container'):
    raise RuntimeError('Owned profile container was not retired')
scans=[]
for _ in range(2):
    live=[p for p in result.get('owned_processes',[]) if
          (now:=o.identity(p['pid'])) and now['start_ticks']==p['start_ticks']]
    containers=[result['container']] if subprocess.run(['docker','inspect',result['container']],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0 else []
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
        raise RuntimeError('Independent profile closure failed')
    time.sleep(1)
print(json.dumps({'schema':'synapse-lie.current-q2-independent-closure.v1',
                  'owned_containers_checked':1,'scans':scans,'release_confirmed':True}))
