# SPDX-License-Identifier: MIT
"""Read-only source/process postflight and collection after the owned GPU window."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import tarfile
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output-name',required=True)
p.add_argument('--extra-attempt',action='append',default=[])
p.add_argument('--extra-capsule',action='append',default=[])
a=p.parse_args()
for name in [a.output_name,*a.extra_attempt,*a.extra_capsule]:
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned evidence/capsule directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules/297a3bccbb062d82'
OUT=ROOT/'evidence'/a.output_name
OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('collector_observer',CAP/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
record={'started_ns':time.time_ns(),'collector':o.identity(os.getpid()),'exit_code':125,'errors':[]}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):
        raise RuntimeError('Lease identity changed')
    record['lease_free_before_acquisition']=True
    final=ROOT/'evidence/tensorfold-v061-c-entry-r3'
    for phase in ('cpu','gpu'):
        if json.loads((final/(phase+'-result.json')).read_text())['exit_code']:
            raise RuntimeError('Final qualification is incomplete: '+phase)
    reference=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    before=json.loads((final/'gpu-reference-before.json').read_text())
    if reference['State']['Running'] or reference['State']['Pid']:
        raise RuntimeError('Reference is running')
    for key in ('Config','HostConfig','Image','Id'):
        if reference[key]!=before[key]:raise RuntimeError('Reference changed: '+key)
    canonical=lambda mounts:sorted(json.dumps(m,sort_keys=True,separators=(',',':')) for m in mounts)
    if canonical(reference['Mounts'])!=canonical(before['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    record['capsules']={}
    for name in ('801f56ba21ff5eba','961e0a8a7fa521a5','ea100c9563f2270e','297a3bccbb062d82','1b1407dca7d55a9e',*a.extra_capsule):
        source=ROOT/'capsules'/name
        manifest=json.loads((source/'source-manifest.json').read_text())
        for path,digest in manifest.items():
            if hashlib.sha256((source/path).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Source capsule changed: '+name+'/'+path)
        record['capsules'][name]={'verified_files':len(manifest),
                                  'manifest_sha256':hashlib.sha256((source/'source-manifest.json').read_bytes()).hexdigest()}
    files={};identities={}
    for name in ('tensorfold-v061-c-entry-r1','tensorfold-v061-c-entry-r2','tensorfold-v061-c-entry-r3','tensorfold-v061-metadata-r1',*a.extra_attempt):
        directory=ROOT/'evidence'/name
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():raise RuntimeError('Evidence symlink refused')
            if not path.is_file():continue
            relative=str(path.relative_to(ROOT/'evidence'))
            files[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
            if path.name.endswith('result.json'):
                value=json.loads(path.read_text())
                candidates=[value.get(k) for k in ('supervisor','child','collector')]
                candidates.extend(value.get('owned_processes',[]))
                for process in candidates:
                    if process and 'pid' in process and 'start_ticks' in process:
                        identities[(process['pid'],process['start_ticks'])]=process
    for (pid,ticks),process in identities.items():
        current=o.identity(pid)
        if current and current['start_ticks']==ticks:raise RuntimeError('Owned process remains: '+str(pid))
    record['owned_identities_absent']=len(identities)
    record['files']=files
    save('verification.json',record)
    archive=OUT/'evidence.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in files:tar.add(ROOT/'evidence'/name,arcname=name,recursive=False)
    record['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    record['archive_bytes']=archive.stat().st_size
    record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns()
    save('verification.json',record)
    os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k!='files'}),flush=True)
raise SystemExit(record['exit_code'])
