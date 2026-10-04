# SPDX-License-Identifier: MIT
"""Independent postflight after the retired native MoE collector."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--collection',required=True)
a=p.parse_args()
if not a.collection or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in a.collection) or a.collection in ('.','..'):
    p.error('Expected a single owned collection directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
OUT=ROOT/'evidence'/a.collection
CAP=ROOT/'capsules/40a0ef04e4f8f47d'
spec=importlib.util.spec_from_file_location('moe_postflight_observer',CAP/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
record={'started_ns':time.time_ns(),'exit_code':125,'errors':[]}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    assert (record['lease']['device'],record['lease']['inode'])==(66306,35395086)
    record['lease_free_before_acquisition']=True
    v=json.loads((OUT/'verification.json').read_text());assert v['exit_code']==0
    identities={(v['collector']['pid'],v['collector']['start_ticks']):v['collector']}
    for name,digest in v['files'].items():
        path=ROOT/'evidence'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
        if path.name.endswith('result.json'):
            result=json.loads(path.read_text())
            candidates=[result.get(k) for k in ('supervisor','child','collector')]+result.get('owned_processes',[])
            for process in candidates:
                if process and 'pid' in process and 'start_ticks' in process:
                    identities[(process['pid'],process['start_ticks'])]=process
    for (pid,ticks),process in identities.items():
        current=o.identity(pid)
        assert not current or current['start_ticks']!=ticks,process
    record['owned_identities_absent_including_collector']=len(identities)
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    previous=json.loads((ROOT/'evidence/native-moe-decode-r2/reference-before.json').read_text())
    assert not current['State']['Running'] and not current['State']['Pid']
    for key in ('Config','HostConfig','Image','Id'):assert current[key]==previous[key],key
    canonical=lambda mounts:sorted(json.dumps(m,sort_keys=True,separators=(',',':')) for m in mounts)
    assert canonical(current['Mounts'])==canonical(previous['Mounts'])
    assert not o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    qualified=json.loads((ROOT/'evidence/native-moe-policy-r2/result.json').read_text())
    assert qualified['exit_code']==0
    for name,digest in qualified['artifacts_sha256'].items():
        assert hashlib.sha256((ROOT/'builds/native-moe-policy-r2/cuda'/name).read_bytes()).hexdigest()==digest,name
    record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    old=ROOT/'builds/native-forward-norm-r1/release/synapse-lie-bench'
    record['previous_native_executable_sha256']=hashlib.sha256(old.read_bytes()).hexdigest()
    assert record['previous_native_executable_sha256']=='7b96b3066cc8d8b3def86aa77d20f68320f5a128add114871bb93db7121ca63a'
    record['archive_sha256']=hashlib.sha256((OUT/'evidence.tar.gz').read_bytes()).hexdigest()
    assert record['archive_sha256']==v['archive_sha256']
    record.update(exit_code=0,gpu_free=True,reference_stopped=True,reference_configuration_preserved=True,
                  files_verified=len(v['files']),capsules_verified=len(v['capsules']))
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();os.close(fd)
    with (OUT/'postflight.json').open('x') as output:output.write(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
