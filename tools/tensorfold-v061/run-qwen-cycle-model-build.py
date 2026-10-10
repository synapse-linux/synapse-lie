# SPDX-License-Identifier: MIT
"""Private full CUDA model SDK build and ARM64 metadata tests; no GPU forward."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True);p.add_argument('--attempt',required=True);a=p.parse_args()
if a.attempt!='native-qwen-cycle-model-build-r2' or len(a.capsule)!=16 or any(x not in '0123456789abcdef' for x in a.capsule):p.error('Expected owned observer attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-deferred-flow-qualification-r2/source'
CURRENT=ROOT/'builds/native-gdn-prefill-restore-r1/source'
PAYLOADS=[ROOT/'capsules'/name for name in ('ea673a7b306771c1','2bd7b8b480cfd2a0','f5a340831f0a77b6','9943588f10efa26d')]
CAP=ROOT/'capsules'/a.capsule;OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/native-gdn-cycle-qualification-r4';BUILD=ROOT/'builds/native-gdn-cycle-qualification-r4'
CANDIDATE=ROOT/'builds'/a.attempt
COMPILED=CANDIDATE/'source';CUDA=CANDIDATE/'cuda'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
o=module('event_observer',SOURCE/'tools/spark-run.py');r=module('event_runner',SOURCE/'tools/spark-container.py')
record={'scope':__doc__,'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'exit_code':125,'errors':[],'arms':[],'production_model_selection':False,'performance_accepted':False,'gpu_model_forward':False}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW);acquired=False;before=None;artifacts={};sources=[CAP,CURRENT,*PAYLOADS]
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
    observer=ROOT/'evidence/native-cuda-event-observer-r2/result.json'
    if digest(observer)!='d83f5a1d4d02c11f0f542217ec46bdb8df42fa9c7891788a95a267867d5a9d57':raise RuntimeError('Observer proof changed')
    previous=json.loads(observer.read_text())
    if previous['exit_code'] or not previous.get('ended_ns'):raise RuntimeError('Observer did not retire')
    old=o.identity(previous['supervisor']['pid'])
    if old and old['start_ticks']==previous['supervisor']['start_ticks']:raise RuntimeError('Previous observer still live')
    sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
    record['api_observer_sha256']=digest(observer)
    failed=ROOT/'evidence/native-qwen-cycle-model-build-r1/result.json'
    if digest(failed)!='6f28508611b9c98db2a4da3f811c692505e21b8476f4e9136c54d314e336c2db':raise RuntimeError('Previous configuration failure changed')
    previous=json.loads(failed.read_text())
    old=o.identity(previous['supervisor']['pid'])
    if previous['exit_code']!=125 or not previous.get('ended_ns') or (old and old['start_ticks']==previous['supervisor']['start_ticks']):raise RuntimeError('Previous build not retired')
    sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
    record['previous_configuration_failure_sha256']=digest(failed)
    if digest(CURRENT/'source-manifest.json')!='40f9b3bd1d560a4b61f687732ce1a9e83a3ec87648bfeebdfeef9aa6fd670a9c':raise RuntimeError('Selected prefill source changed')
    preserved();record['retained_artifacts_sha256']=artifacts
    if o.reference_processes():raise RuntimeError('Reference active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    if os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize<12*1024**3:raise RuntimeError('Insufficient persistent build space')
    CANDIDATE.mkdir(exist_ok=False);shutil.copytree(CURRENT,COMPILED)
    baseline=json.loads((CURRENT/'source-manifest.json').read_text());manifest=dict(baseline);seen=set()
    for payload in PAYLOADS+[CAP]:
        for name,h in json.loads((payload/'source-manifest.json').read_text()).items():
            if name in seen:raise RuntimeError('Duplicated integration delta: '+name)
            seen.add(name);target=COMPILED/name;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((payload/name).read_bytes());manifest[name]=h
    changed=sorted(name for name in baseline if baseline[name]!=manifest[name])
    if any(name.startswith('kernels/') for name in changed):raise RuntimeError('Existing numerical kernel changed')
    (COMPILED/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    record.update(compiled_source=str(COMPILED),compiled_source_manifest_sha256=digest(COMPILED/'source-manifest.json'),
        runtime_changes=changed,new_files=sorted(set(manifest)-set(baseline)),existing_numerical_kernels_preserved=True)
    sources.append(COMPILED);preserved()
    mounts=[(str(x),str(x),False) for x in sources]+[(str(CANDIDATE),str(CANDIDATE),True),(str(OUT),str(OUT),True)]
    targets=['synapse-lie-bench','test-linear-cycle','test-cuda-state-owner','test-qwen-graph-owner',
             'test-qwen-session-owner','test-generation','test-cuda-generation-owner','test-cuda-bench-owner','test-gdn-cycle','test-linear-layer']
    commands=[('sdk-configure',['cmake','-S',str(COMPILED),'-B',str(CUDA),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark',
        '-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release']),
        ('sdk-build',['cmake','--build',str(CUDA),'--parallel','2','--target',*targets]),
        ('cpu-integration',['ctest','--test-dir',str(CUDA),'--output-on-failure','-R',
         '^(linear-cycle-owner-cpu|gdn-cycle-owner-cpu|cuda-bench-owner-cpu|cuda-generation-owner-cpu|reactive-generation-cpu|qwen-session-owner-cpu|qwen-graph-owner-cpu|cuda-state-owner-cpu|linear-layer-contract-cpu)$'])]
    for name,argv in commands:
        dest=OUT/name;dest.mkdir();record['arms'].append({'name':name,'argv':argv,'exit_code':None});save('result.json',record)
        code=r.run(ROOT,SOURCE,dest,argv,mounts=mounts,env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':''},
                   gpu=False,budget_mib=8192,timeout=7200,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Owned model build arm failed: '+name)
    record['candidate_artifacts_sha256']={str(path.relative_to(CUDA)):digest(path) for path in CUDA.iterdir()
        if path.is_file() and (path.suffix=='.a' or path.name in targets)}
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
