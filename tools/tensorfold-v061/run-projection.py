# SPDX-License-Identifier: MIT
"""Isolate original/native output projection and writeback on retained GPU data."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True)
p.add_argument('--attempt',required=True)
a=p.parse_args()
for name in (a.capsule,a.attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;BUILD.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/original-forward-order-r2'
BASE=ROOT/'capsules/83a3df4992267f92'
CACHE=ROOT/'cache/tensorfold-path-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('projection_observer',CAP/'tools/spark-run.py')
r=module('projection_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Original-weight output projection/writeback on retained original GPU inputs; numerical operator diagnostic only, no CPU model forward or performance evidence',
        'exit_code':125,'errors':[],'arms':[]}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    manifest=json.loads((CAP/'source-manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((CAP/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
    record['source_files_verified']=len(manifest)
    previous=json.loads((PRIOR/'result.json').read_text())
    if previous['exit_code']:raise RuntimeError('Original GPU capture did not complete')
    files=json.loads((PRIOR/'activation-manifest.json').read_text())
    record['capture_files_verified']={}
    for name in ('hc-000-h.bf16','hc-000-inject.bf16','hc-001-h.bf16','hc-001-pss.f32','hc-001-normed.bf16','hc-001-norm_sums.f32','gdn-000-output.bf16','gdn-000-sums.f32'):
        name='original-activations/'+name
        actual=hashlib.sha256((PRIOR/name).read_bytes()).hexdigest()
        if actual!=files[name]:raise RuntimeError('Original GPU capture changed: '+name)
        record['capture_files_verified'][name]=actual
    upstream=json.loads((BASE/'SOURCE-MANIFEST.json').read_text())
    for name,digest in upstream.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Original capsule changed: '+name)
    record['original_source_files_verified']=len(upstream)
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(CAP),str(CAP),False),(str(PRIOR),str(PRIOR),False),(str(BASE),str(BASE),False),(str(CACHE),str(CACHE),True),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(BUILD),str(BUILD),True),(str(OUT),str(OUT),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    b=BUILD/'release'
    commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
              ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-projection-capture']]
    body='import json,subprocess,sys\ncommands='+repr(commands)+'\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
    original=OUT/'original-captures';original.mkdir()
    native=OUT/'native-captures';native.mkdir()
    env.update(TORCH_EXTENSIONS_DIR=str(CACHE/'torch'),TRITON_CACHE_DIR=str(CACHE/'triton'),MAX_JOBS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    reference=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-projection.py'),'--source',str(BASE),'--model',str(MODEL),'--input',str(PRIOR/'original-activations'),'--output',str(original)]
    candidate=[str(b/'test-cuda-projection-capture'),str(PRIOR/'original-activations'),str(original),str(native),str(MODEL)]
    checked=OUT/'memcheck-captures';checked.mkdir()
    sanitizer=['compute-sanitizer','--tool','memcheck','--error-exitcode','99',str(b/'test-cuda-projection-capture'),str(PRIOR/'original-activations'),str(original),str(checked),str(MODEL)]
    cases=[('build',['python3','-B','-c',body],False),('original',reference,True),('native',candidate,True),('memcheck',sanitizer,True)]
    for name,argv,gpu in cases:
        proof=OUT/name;proof.mkdir()
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=gpu,budget_mib=4096,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Projection diagnostic failed: '+name)
    def compare(left,right,width):
        x,y=left.read_bytes(),right.read_bytes()
        if len(x)!=len(y):raise RuntimeError('Projection capture shape differs')
        return {'elements':len(x)//width,'exact_elements':sum(x[i:i+width]==y[i:i+width] for i in range(0,len(x),width)),'exact':x==y,'left_sha256':hashlib.sha256(x).hexdigest(),'right_sha256':hashlib.sha256(y).hexdigest()}
    record['packed_weight_comparison']=compare(original/'original-packed.bin',native/'native-packed.bin',1)
    record['capture_comparison']={}
    for mode in ('prefill','affine'):
        for suffix,width in (('branch.bf16',2),('h.bf16',2),('pss.f32',4)):
            name=mode+'-'+suffix
            record['capture_comparison'][name]=compare(original/name,native/name,width)
    for suffix,width in (('h.bf16',2),('pss.f32',4)):
        record['capture_comparison']['reference-'+suffix]=compare(original/('prefill-'+suffix),native/('reference-'+suffix),width)
        record['capture_comparison']['original-retained-'+suffix]=compare(PRIOR/'original-activations'/('hc-001-'+suffix),original/('prefill-'+suffix),width)
    for name,width in (('norm-scale.f32',4),('norm-output.bf16',2),('norm-sums.f32',4)):
        record['capture_comparison'][name]=compare(original/name,native/name,width)
    for expected,actual,width in (('hc-001-normed.bf16','norm-output.bf16',2),('hc-001-norm_sums.f32','norm-sums.f32',4)):
        result=compare(PRIOR/'original-activations'/expected,original/actual,width)
        record['capture_comparison']['original-retained-'+actual]=result
        if not result['exact']:raise RuntimeError('Isolated original norm differs from full capture')
    record['isolated_original_reproduces_full_capture']=all(record['capture_comparison']['original-retained-'+suffix]['exact'] for suffix in ('h.bf16','pss.f32'))
    if not record['isolated_original_reproduces_full_capture']:raise RuntimeError('Isolated original differs from full original capture')
    for path in native.glob('*'):
        if path.read_bytes()!=(checked/path.name).read_bytes():raise RuntimeError('Sanitizer capture differs')
    record['sanitizer_outputs_exact']=True
    save('activation-manifest.json',{str(path.relative_to(OUT)):hashlib.sha256(path.read_bytes()).hexdigest() for directory in (original,native,checked) for path in directory.glob('*')})
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k!='capture_comparison'}),flush=True);raise SystemExit(record['exit_code'])
