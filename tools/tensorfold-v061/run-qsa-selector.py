# SPDX-License-Identifier: MIT
"""Restore and qualify original long-QSA dispatch/listing; no model or throughput claim."""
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
if a.attempt!='native-qsa-selector-r1' or len(a.capsule)!=16 or any(x not in '0123456789abcdef' for x in a.capsule):p.error('Expected owned selector attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
SOURCE=ROOT/'builds/native-output-slices-build-r1/source';SDK=ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;CACHE=ROOT/'cache'/a.attempt

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);return v

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')

o=module('selector_observer',SOURCE/'tools/spark-run.py');r=module('selector_runner',SOURCE/'tools/spark-container.py')
record={'scope':__doc__,'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'exit_code':125,'errors':[],'arms':[],'algorithmic_parity_accepted':False,'selector_qualified':False,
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
    prior=ROOT/'evidence/native-output-slices-model-r1/result.json'
    expected='d896e56f1a1c8ebd79ec2eb80615c6dd450354938a901e5057bada07831ec61d'
    if digest(prior)!=expected:raise RuntimeError('Previous model receipt changed')
    previous=json.loads(prior.read_text());now=o.identity(previous['supervisor']['pid'])
    if previous['exit_code'] or not previous.get('ended_ns') or (now and now['start_ticks']==previous['supervisor']['start_ticks']):raise RuntimeError('Previous model controller not successfully retired')
    if not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free','complete_model_qualified','output_boundary_qualified')):raise RuntimeError('Previous model/postflight gate missing')
    artifacts[str(prior)]=expected;artifacts.update(previous['retained_artifacts_sha256'])
    for path in previous['source_files_verified']:
        if Path(path) not in sources:sources.append(Path(path))
    if digest(SOURCE/'source-manifest.json')!='b33833d20ea28c5e58fc4d770f4aab8951d29155967ea6176c1cb4070e7a6230':raise RuntimeError('Compiled source manifest changed')
    if digest(CAP/'src/cuda_qsa_contract.c')!=digest(SOURCE/'src/cuda_qsa_contract.c'):raise RuntimeError('Unexpected C contract arithmetic change')
    for path in ('CMakeFiles/lie_cuda_qsa.dir/flags.make','CMakeFiles/lie_cuda_qsa.dir/includes_CUDA.rsp'):
        artifacts[str(SDK/path)]=digest(SDK/path)
    preserved();record['retained_artifacts_sha256']=dict(artifacts)
    if o.reference_processes():raise RuntimeError('Reference active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    CACHE.mkdir(exist_ok=False)
    mounts=[(str(x),str(x),False) for x in sources]+[(str(SDK),str(SDK),False)]
    BUILD.mkdir(exist_ok=False);mounts += [(str(x),str(x),True) for x in (BUILD,OUT,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','TRITON_CACHE_DIR':str(CACHE/'triton'),
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1',
         'UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    def arm(name,argv,gpu):
        dest=OUT/name;dest.mkdir();record['arms'].append({'name':name,'argv':argv,'exit_code':None});save('result.json',record)
        code=r.run(ROOT,SOURCE,dest,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),
                   gpu=gpu,budget_mib=8192 if gpu else 4096,timeout=3600,lease_fd=fd,
                   thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Owned selector arm failed: '+name)
    b=BUILD/'cuda'
    arm('build',['python3','-B',str(CAP/'tools/tensorfold-v061/build-qsa-selector.py'),'--capsule',str(CAP),
        '--source',str(SOURCE),'--sdk',str(SDK),'--output',str(b)],False)
    for name in ('libqsa-selector.so','test-qsa-release','test-qsa-asan'):
        artifacts[str(b/name)]=digest(b/name)
    record['candidate_artifacts_sha256']={name:artifacts[str(b/name)] for name in ('libqsa-selector.so','test-qsa-release','test-qsa-asan')}
    for kind in ('release','asan'):
        for shape in ('small','long'):
            arm(kind+'-'+shape,[str(b/('test-qsa-'+kind)),shape],True)
    arm('original-selector',['python3','-B',str(CAP/'tools/tensorfold-v061/compare-original-qsa-selector.py'),
        '--source',str(BASE),'--library',str(b/'libqsa-selector.so'),'--output',str(OUT)],True)
    controls=json.loads((OUT/'original-selector-controls.json').read_text())
    if controls['exit_code'] or len(controls['controls'])!=30 or not all(x['ids_exact'] and x['counts_exact'] and x['sparse_exact'] and x['native_status_zero'] and x['inputs_immutable'] for x in controls['controls']):raise RuntimeError('Original selector matrix incomplete')
    for sanitizer in ('memcheck','initcheck','racecheck','synccheck'):
        arm(sanitizer,['compute-sanitizer','--tool',sanitizer,'--error-exitcode','99',str(b/'test-qsa-release'),'geometry'],True)
    record.update(exit_code=0,selector_qualified=True,original_controls=30,original_controls_sha256=digest(OUT/'original-selector-controls.json'),
                  geometry_policy='TB4096/8 warps for rows>=64, TB8192/16 warps otherwise; 4 radix passes; tile-wide listing; stop at TOP',
                  actual_context_model_qualification=False)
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
