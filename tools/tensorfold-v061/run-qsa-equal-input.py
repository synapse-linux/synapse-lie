# SPDX-License-Identifier: MIT
"""Replay actual original128K QSA inputs through native and original kernels, without model loading."""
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
BASE=ROOT/'capsules/801f56ba21ff5eba'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;BUILD.mkdir(exist_ok=False)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('round_core_observer',CAP/'tools/spark-run.py')
r=module('round_core_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Equal-input actual original128K QSA query/pooled prefix/score replay; no model load, CPU forward, upstream-model parity or timing acceptance',
        'exit_code':125,'errors':[],'arms':[],'build_subdir':'cuda'}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    manifest=json.loads((CAP/'source-manifest.json').read_text())
    for name,digest in manifest.items():
        if hashlib.sha256((CAP/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
    record['source_files_verified']=len(manifest)
    ancestor=ROOT/'capsules/6c592c7d38d9b314'
    prior=json.loads((ancestor/'source-manifest.json').read_text())
    runtime=[name for name in prior if name.startswith(('src/','include/','kernels/')) or name in ('CMakeLists.txt','tools/cuda-bench.c')]
    for name in runtime:
        if manifest.get(name)!=prior[name] or hashlib.sha256((ancestor/name).read_bytes()).hexdigest()!=prior[name]:raise RuntimeError('Qualified production source changed: '+name)
    record['production_files_identical']=len(runtime);record['production_changes']=[]
    record['reactive_runtime_preserved']=True
    qualified=json.loads((ROOT/'evidence/native-qsa-layout-r1/result.json').read_text())
    if qualified['exit_code'] or len(qualified['arms'])!=20 or any(arm['exit_code'] for arm in qualified['arms']):raise RuntimeError('Original-layout qualification is incomplete')
    compiled=ROOT/'builds/native-qsa-layout-r1/cuda'
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((compiled/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified artifact changed: '+name)
    record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    capture_dir=ROOT/'evidence/native-qsa-capture-r2'
    capture=json.loads((capture_dir/'result.json').read_text())
    if not any(arm['name']=='original-v061' and arm.get('exit_code')==0 for arm in capture['arms']) or capture.get('fields_compared')!=72:raise RuntimeError('Actual original GPU fields are incomplete')
    witness=json.loads((capture_dir/'field-comparison.json').read_text())
    inputs=capture_dir/'original-activations';record['original_inputs_sha256']={}
    for row in witness['fields']:
        if row['field'] not in ('query','pooled','scores','ids','count','sparse'):continue
        name=f"layer-{row['layer']:02d}-{row['field']}.bin";data=(inputs/name).read_bytes()
        if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['original_sha256']:raise RuntimeError('Original model witness changed: '+name)
        record['original_inputs_sha256'][name]=row['original_sha256']
    if len(record['original_inputs_sha256'])!=72:raise RuntimeError('Original replay input set incomplete')
    record.update(actual_original_capture_controller_exit_code=capture['exit_code'],original_model_row_position=131071,replay_position=131072,complete_blocks=32768,pool_stage='No newly complete block; imported original pooled keys remain unchanged',selection_replayed=True,selection_position=131071,selection_context=131072)
    original=json.loads((BASE/'source-manifest.json').read_text())
    for name,digest in original.items():
        if hashlib.sha256((BASE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Original source capsule changed: '+name)
    record['original_source_files_verified']=len(original)
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    score=ROOT/'evidence/native-qsa-layout-r1/current-original-scores.cubin'
    if hashlib.sha256(score.read_bytes()).hexdigest()!='6319c27fd36505b2e82c4e314fffb389e742ca89a58e42e7e60b62006c417d6d':raise RuntimeError('Original cubin changed')
    record['original_cubin_sha256']=hashlib.sha256(score.read_bytes()).hexdigest()
    body="""from pathlib import Path
import hashlib,json,shlex,subprocess,sys
cap=Path(CAP_VALUE);qualified=Path(COMPILED_VALUE);out=Path(BUILD_VALUE)
def expanded(items):
    for item in items:
        if item.startswith('@'):yield from expanded(shlex.split((qualified/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((qualified/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
for mode in ('release','asan'):
    flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if mode=='asan' else []
    obj=out/(mode+'.o');executable=out/('test-cuda-qsa-equal-input-'+mode)
    commands=[['cc','-O2','-std=c17','-UNDEBUG']+flags+['-I'+str(cap/'include'),'-I/usr/local/cuda/include','-c',str(cap/'tests/cuda_qsa_equal_input.c'),'-o',str(obj)]]
    link=[];i=0
    while i<len(old):
        item=old[i]
        if item.startswith('-Wl,--dependency-file='):i+=1;continue
        if item=='-o':link.extend(['-o',str(executable)]);i+=2;continue
        if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.append(str(obj))
        elif item.startswith('lib') and item.endswith('.a'):link.append(str(qualified/item))
        elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(qualified/item))
        else:link.append(item)
        i+=1
    link.extend(flags+['-lcuda']);commands.append(link)
    for argv in commands:
        code=subprocess.run(argv).returncode
        print(json.dumps({'command':argv,'exit_code':code}),flush=True)
        if code:sys.exit(code)
""".replace('CAP_VALUE',repr(str(CAP))).replace('COMPILED_VALUE',repr(str(compiled))).replace('BUILD_VALUE',repr(str(BUILD)))
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,compiled,inputs,score.parent)]+[(str(OUT),str(OUT),True),(str(BUILD),str(BUILD),True)]
    proof=OUT/'build';proof.mkdir()
    code=r.run(ROOT,CAP,proof,['python3','-B','-c',body],mounts=mounts,env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'},budget_mib=4096,timeout=1800,lease_fd=fd)
    record['arms'].append({'name':'build','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('Actual-input replay build failed')
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'}
    command=[str(BUILD/'test-cuda-qsa-equal-input-release'),str(inputs),str(score)]
    arms=[('actual-input-release',command),('actual-input-asan',[str(BUILD/'test-cuda-qsa-equal-input-asan'),str(inputs),str(score)])]
    for sanitizer in ('memcheck','initcheck','racecheck','synccheck'):
        arms.append(('actual-input-'+sanitizer,['compute-sanitizer','--tool',sanitizer,'--error-exitcode','99']+command))
    for name,argv in arms:
        proof=OUT/name;proof.mkdir()
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=2048,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:raise RuntimeError('Actual-input score replay failed: '+name)
    record['actual_score_values_per_arm']=12*32768
    record['artifacts_sha256']={name:hashlib.sha256((BUILD/name).read_bytes()).hexdigest() for name in ('test-cuda-qsa-equal-input-release','test-cuda-qsa-equal-input-asan')}
    record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canonical=lambda mounts:sorted(json.dumps(m,sort_keys=True,separators=(',',':')) for m in mounts)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
        record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
