# SPDX-License-Identifier: MIT
"""Qualify compiled multi attention against unchanged original GPU operators, under the dedicated .158 lease."""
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
if a.attempt!='native-attn-multi-equal-input-r5' or len(a.capsule)!=16 or any(x not in '0123456789abcdef' for x in a.capsule):p.error('Expected owned multi equal-input attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
SOURCE=ROOT/'builds/native-attn-multi-build-r1/source';SDK=ROOT/'builds/native-attn-multi-build-r1/cuda'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;CACHE=ROOT/'cache'/a.attempt;COMPILED=BUILD/'source'
FLAGS=ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')

o=module('multi_observer',SOURCE/'tools/spark-run.py');r=module('multi_runner',SOURCE/'tools/spark-container.py')
record={'scope':__doc__,'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'exit_code':125,'errors':[],'arms':[],'algorithmic_parity_accepted':False,'gpu_operator_qualified':False,'selected_model_integration':False,
        'complete_model_qualified':False,'gpu_model_forward':False,'performance_accepted':False,'timings_usable':False}
sources=[CAP,BASE,SOURCE];artifacts={};before=None;acquired=False
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)

def preserved():
    for source in sources:
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,h in manifest.items():
            if digest(source/name)!=h:raise RuntimeError('Frozen source changed: '+str(source/name))
        record.setdefault('source_files_verified',{})[str(source)]=len(manifest)
    for name,h in artifacts.items():
        if digest(Path(name))!=h:raise RuntimeError('Retained artifact changed: '+name)

try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease identity changed')
    prior=ROOT/'evidence/native-attn-multi-build-r1/result.json'
    expected='d16fab1739318666121aff6fc1435579252392f4fcfdafa59fa7d8087bdf2abb'
    if digest(prior)!=expected:raise RuntimeError('Candidate build receipt changed')
    previous=json.loads(prior.read_text());now=o.identity(previous['supervisor']['pid'])
    if previous['exit_code'] or not previous.get('ended_ns') or (now and now['start_ticks']==previous['supervisor']['start_ticks']):raise RuntimeError('Candidate build not successfully retired')
    if not previous['candidate_built'] or not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free')):raise RuntimeError('Candidate build/postflight gate missing')
    artifacts[str(prior)]=expected;artifacts.update(previous['retained_artifacts_sha256'])
    artifacts.update({str(SDK/name):h for name,h in previous['candidate_artifacts_sha256'].items()})
    for attempt,h in [('native-attn-multi-equal-input-r1','80c74a42531d36c0e11d1139bdf99bd5f12b2f9d8623e59eddc3aa6013d21446'),('native-attn-multi-equal-input-r2','8ac07fd7d4f80b4b340b88277e426e81aa6ab4d0eda36304d1a8efaa2a76cd92'),('native-attn-multi-equal-input-r3','093aa418635c2776ac2c0e7cb63436bf02bc37fa7cfdeab06ddde036c8b3929a')]:
        failed=ROOT/'evidence'/attempt/'result.json'
        if digest(failed)!=h:raise RuntimeError('Retained diagnostic failure changed')
        retained=json.loads(failed.read_text());active=o.identity(retained['supervisor']['pid'])
        if retained['exit_code']!=125 or not retained.get('ended_ns') or (active and active['start_ticks']==retained['supervisor']['start_ticks']):raise RuntimeError('Failed diagnostic controller not retired')
        if not all(retained.get(k) is True for k in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free')):raise RuntimeError('Failed diagnostic postflight incomplete')
        artifacts[str(failed)]=h
        for path in retained['source_files_verified']:
            if Path(path) not in sources:sources.append(Path(path))
    witness=ROOT/'evidence/native-attn-multi-equal-input-r4/result.json'
    wh='fbf9173848d2d8507c35ee89adaf53d90441196e2b4f90754b8d448f135b16b6'
    if digest(witness)!=wh:raise RuntimeError('Original compiler witness changed')
    wr=json.loads(witness.read_text());active=o.identity(wr['supervisor']['pid'])
    if wr['exit_code'] or not wr.get('ended_ns') or not wr['original_compiler_witness'] or (active and active['start_ticks']==wr['supervisor']['start_ticks']):raise RuntimeError('Original compiler witness not retired')
    if not all(wr.get(k) is True for k in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free')):raise RuntimeError('Original compiler witness postflight incomplete')
    artifacts[str(witness)]=wh
    for path in wr['source_files_verified']:
        if Path(path) not in sources:sources.append(Path(path))
    for path in previous['source_files_verified']:
        if Path(path) not in sources:sources.append(Path(path))
    if digest(SOURCE/'source-manifest.json')!='3f6f8f90f685b5a89048bbdce618c0cb5aa20a1da334a53905805637a694aadf':raise RuntimeError('Compiled source manifest changed')
    preserved();record['retained_artifacts_sha256']=dict(artifacts)
    if o.reference_processes():raise RuntimeError('Reference active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    CACHE.mkdir(exist_ok=False)
    mounts=[(str(x),str(x),False) for x in sources]+[(str(SDK),str(SDK),False),(str(FLAGS),str(FLAGS),False)]
    BUILD.mkdir(exist_ok=False);mounts += [(str(x),str(x),True) for x in (BUILD,OUT,CACHE)]
    shutil.copytree(SOURCE,COMPILED)
    manifest=json.loads((SOURCE/'source-manifest.json').read_text())
    delta='kernels/cuda/attention.cu'
    (COMPILED/delta).write_bytes((CAP/delta).read_bytes());manifest[delta]=digest(CAP/delta)
    if manifest[delta]==digest(SOURCE/delta):raise RuntimeError('Expected numerical order correction missing')
    (COMPILED/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    sources.append(COMPILED)
    record['production_changes']=[delta];record['compiled_source_manifest_sha256']=digest(COMPILED/'source-manifest.json')
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','TRITON_CACHE_DIR':str(CACHE/'triton'),
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1',
         'UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    def arm(name,argv,gpu):
        dest=OUT/name;dest.mkdir();record['arms'].append({'name':name,'argv':argv,'exit_code':None});save('result.json',record)
        code=r.run(ROOT,SOURCE,dest,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),
                   gpu=gpu,budget_mib=8192 if gpu else 4096,timeout=3600,lease_fd=fd,
                   thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Owned multi control arm failed: '+name)
    candidate=BUILD/'cuda'
    arm('sdk-attention-delta',['python3','-B',str(CAP/'tools/tensorfold-v061/build-attn-multi-sdk.py'),'--source',str(COMPILED),'--sdk',str(FLAGS),'--archive-base',str(SDK),'--output',str(candidate),'--attention-only'],False)
    new=json.loads((candidate/'artifacts.json').read_text())
    changed=[name for name,h in previous['candidate_artifacts_sha256'].items() if new[name]!=h]
    if changed!=['liblie_cuda_attention.a'] or len(new)!=len(previous['candidate_artifacts_sha256']):raise RuntimeError('Unexpected candidate archive delta')
    artifacts.update({str(candidate/name):h for name,h in new.items()});record['candidate_artifacts_sha256']=new
    record['unchanged_archive_count']=len(new)-1
    arm('build-facade',['python3','-B',str(CAP/'tools/tensorfold-v061/build-attn-multi-facade.py'),'--source',str(COMPILED),'--capsule',str(CAP),'--archives',str(candidate),'--output',str(BUILD/'diagnostic')],False)
    library=BUILD/'diagnostic/libattn-multi-diagnostic.so';artifacts[str(library)]=digest(library)
    record['diagnostic_library_sha256']=artifacts[str(library)]
    save('facade-build.json',json.loads((BUILD/'diagnostic/result.json').read_text()));save('facade-commands.json',json.loads((BUILD/'diagnostic/commands.json').read_text()))
    save('sdk-delta-commands.json',json.loads((candidate/'commands.json').read_text()))
    probe=['python3','-B',str(CAP/'tools/tensorfold-v061/probe-attn-multi.py'),'--source',str(BASE),'--library',str(library)]
    arm('ordinary',probe+['--output',str(OUT/'ordinary-fields')],True)
    result=json.loads((OUT/'ordinary-fields/controls.json').read_text())
    if result['exit_code'] or len(result['controls'])!=13:raise RuntimeError('Original multi ordinary matrix incomplete')
    arm('fault-recovery',probe+['--matrix','fault','--output',str(OUT/'fault-fields')],True)
    fault=json.loads((OUT/'fault-fields/controls.json').read_text())
    if fault['exit_code'] or len(fault['controls'])!=2:raise RuntimeError('Multi fault/recovery matrix incomplete')
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        arm(tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99']+probe+['--matrix','fault','--output',str(OUT/(tool+'-fields'))],True)
    record.update(exit_code=0,gpu_operator_qualified=True,ordinary_controls=13,fault_controls_per_configuration=2,
        ordinary_fields_sha256=digest(OUT/'ordinary-fields/controls.json'),fault_fields_sha256=digest(OUT/'fault-fields/controls.json'),
        synthetic_context_bound=1048576,actual_context_model_qualification=False)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd,ROOT/'coordination/gpu.lock');preserved()
            after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
            if before:
                for key in ('Id','Image','Config','HostConfig'):
                    if before[key]!=after[key]:raise RuntimeError('Reference configuration changed: '+key)
                canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
                if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied after run')
            record.update(sources_and_artifacts_preserved=True,reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
        except BaseException as error:
            record['exit_code']=125;record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
