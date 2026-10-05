# SPDX-License-Identifier: MIT
"""Fresh leased diagnostic of initcheck API completion; no model/build/tuning."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True);p.add_argument('--attempt',required=True);a=p.parse_args()
if a.attempt!='native-cuda-event-observer-r2' or len(a.capsule)!=16 or any(x not in '0123456789abcdef' for x in a.capsule):p.error('Expected owned observer attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-deferred-flow-qualification-r2/source'
CAP=ROOT/'capsules'/a.capsule;OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/native-gdn-cycle-qualification-r4';BUILD=ROOT/'builds/native-gdn-cycle-qualification-r4'
DEPENDENCIES=[ROOT/'builds'/name for name in ('native-gdn-io-build-r1','native-gdn-tree-build-r1','native-window-shift-qualification-r1')]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
o=module('event_observer',SOURCE/'tools/spark-run.py');r=module('event_runner',SOURCE/'tools/spark-container.py')
record={'scope':__doc__,'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'exit_code':125,'errors':[],'arms':[],'production_model_selection':False,'performance_accepted':False,'gpu_model_forward':False}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW);acquired=False;before=None;artifacts={};sources=[CAP]
def preserved():
    for path,h in artifacts.items():
        if digest(Path(path))!=h:raise RuntimeError('Previous artifact changed: '+path)
    for root in sources:
        manifest=json.loads((root/'source-manifest.json').read_text())
        for name,h in manifest.items():
            if digest(root/name)!=h:raise RuntimeError('Frozen source changed: '+str(root/name))
        record.setdefault('source_files_verified',{})[str(root)]=len(manifest)
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
    lease=o.check_lease(fd,ROOT/'coordination/gpu.lock');record['lease']=lease
    if (lease['device'],lease['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    if digest(PRIOR/'result.json')!='5e580f42ceb586271bc7278ae609c24632513ff52a39b527f78620cf08e637bc':raise RuntimeError('Frozen failed qualification changed')
    prior=json.loads((PRIOR/'result.json').read_text())
    if prior['exit_code']!=125 or not prior['ended_ns'] or not all(prior.get(x) is True for x in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free')):raise RuntimeError('Prior qualification did not retire')
    now=o.identity(prior['supervisor']['pid'])
    if now and now['start_ticks']==prior['supervisor']['start_ticks']:raise RuntimeError('Previous supervisor still live')
    artifacts=dict(prior['retained_artifacts_sha256']);artifacts.update({str(BUILD/name):h for name,h in prior['candidate_artifacts_sha256'].items()})
    if len(artifacts)!=99:raise RuntimeError('Prior artifact inventory differs')
    sources += [Path(x) for x in prior['source_files_verified'] if Path(x) not in sources]
    failed=ROOT/'evidence/native-cuda-event-observer-r1/result.json'
    previous=json.loads(failed.read_text())
    if previous['exit_code']!=125 or not previous.get('ended_ns') or previous['arms']!=[{'name':'ordinary','exit_code':125}]:raise RuntimeError('Previous loader failure differs')
    old=o.identity(previous['supervisor']['pid'])
    if old and old['start_ticks']==previous['supervisor']['start_ticks']:raise RuntimeError('Previous observer still live')
    sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
    record['previous_loader_failure_sha256']=digest(failed)
    preserved();record['retained_artifacts_sha256']=artifacts
    if o.reference_processes():raise RuntimeError('Reference active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    mounts=[(str(x),str(x),False) for x in (CAP,SOURCE,BUILD,*DEPENDENCIES)]+[(str(OUT),str(OUT),True)]
    for control in ('ordinary','initcheck'):
        dest=OUT/control;dest.mkdir()
        argv=['python3','-B',str(CAP/'tools/tensorfold-v061/probe-cuda-event-observer.py'),
              '--library',str(BUILD/'libgdn-cycle.so'),'--control',control,'--output',str(dest/'operator')]
        if control=='initcheck':argv=['compute-sanitizer','--tool','initcheck','--error-exitcode','99',*argv]
        record['arms'].append({'name':control,'exit_code':None});save('result.json',record)
        code=r.run(ROOT,SOURCE,dest,argv,mounts=mounts,env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','LD_LIBRARY_PATH':':'.join(str(x) for x in DEPENDENCIES)},
                   gpu=True,budget_mib=4096,timeout=120,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Observer arm failed: '+control)
        observed=json.loads((dest/'operator/result.json').read_text())
        if observed['exit_code'] or observed['errors']:raise RuntimeError('Observer result incomplete')
        record.setdefault('observations',{})[control]=observed
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd,ROOT/'coordination/gpu.lock');preserved()
            after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
            if before:
                for key in ('Id','Image','Config','HostConfig'):
                    if before[key]!=after[key]:raise RuntimeError('Reference configuration changed')
                canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
                if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU still occupied')
            record.update(sources_and_artifacts_preserved=True,reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
        except BaseException as error:record['exit_code']=125;record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
