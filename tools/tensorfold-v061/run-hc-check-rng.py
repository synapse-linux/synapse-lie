# SPDX-License-Identifier: MIT
"""Qualify the native private HC CUDA RNG and both original weight layouts."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt'):p.add_argument('--'+key,required=True)
a=p.parse_args()
for v in (a.capsule,a.attempt):
    if not v or v in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in v):p.error('Expected one owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
SOURCE=ROOT/'builds/native-hc-tiled-loader-r2/source';QUALIFIED=ROOT/'builds/native-hc-tiled-loader-r2/cuda'
FROZEN=ROOT/'evidence/native-prefill-upmix-qualification-r1/original-fixtures'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False);BUILD=ROOT/'builds'/a.attempt
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
o=module('hc_check_rng_observer',SOURCE/'tools/spark-run.py');r=module('hc_check_rng_runner',SOURCE/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Private RNG/counter and GPU byte-layout diagnostic only; no model forward, self-check activation or performance acceptance',
        'production_files_changed':0,'production_model_selection':False,'exit_code':125,'errors':[],'arms':[]}
before=None;qualified=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    for source in (CAP,BASE,SOURCE):
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,h in manifest.items():
            if digest(source/name)!=h:raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('source_files_verified',{})[str(source)]=len(manifest)
    qualified=json.loads((ROOT/'evidence/native-hc-tiled-loader-r2/result.json').read_text())
    if qualified['exit_code'] or len(qualified['arms'])!=14 or any(v['exit_code'] for v in qualified['arms']) or qualified['compiled_source']!=str(SOURCE) or qualified['production_files_verified']!=183:raise RuntimeError('Current production qualification is incomplete')
    if digest(SOURCE/'source-manifest.json')!=qualified['compiled_source_manifest_sha256']:raise RuntimeError('Qualified source binding changed')
    for name,h in qualified['artifacts_sha256'].items():
        if digest(QUALIFIED/name)!=h:raise RuntimeError('Qualified artifact changed: '+name)
    record['compiled_source_manifest_sha256']=qualified['compiled_source_manifest_sha256'];record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    frozen=json.loads((FROZEN/'result.json').read_text())
    if frozen['exit_code'] or not frozen['native_original_selfcheck_passed'] or len(frozen['fixture_manifest'])!=66:raise RuntimeError('Frozen unchanged-original self-check fixtures differ')
    for name,v in frozen['fixture_manifest'].items():
        if digest(FROZEN/name)!=v['sha256'] or (FROZEN/name).stat().st_size!=v['bytes']:raise RuntimeError('Frozen input/output changed: '+name)
    record['frozen_fixture_report_sha256']=digest(FROZEN/'result.json')
    if o.reference_processes():raise RuntimeError('Reference active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    free=os.statvfs(ROOT);record['free_disk_bytes_before']=free.f_bavail*free.f_frsize
    if record['free_disk_bytes_before']<2*1024**3:raise RuntimeError('Insufficient persistent evidence space')
    BUILD.mkdir(exist_ok=False)
    mounts=[(str(x),str(x),False) for x in (CAP,BASE,SOURCE,QUALIFIED,FROZEN)]+[(str(x),str(x),True) for x in (OUT,BUILD,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
         'TENSORFOLD_NO_UPDATE_CHECK':'1','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),
         'MAX_JOBS':'2','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    body="""import json,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);source=Path(SOURCE_VALUE);build=Path(BUILD_VALUE)
common=['-O3','-g','-Wall','-Wextra','-Wpedantic','-Werror','-std=c17','-UNDEBUG','-D_POSIX_C_SOURCE=200809L',
        '-I'+str(cap/'include'),'-I'+str(source/'include'),'-I/usr/local/cuda/include']
commands=[['cc',*common,'-fPIC','-c',str(cap/'src/cuda_hc_check_rng_contract.c'),'-o',str(build/'contract.o')],
          ['nvcc','-O3','--fmad=true','-std=c++17','-arch=sm_121','-lineinfo','-Xptxas=-v','-Xcompiler=-fPIC',
           '-I'+str(cap/'include'),'-I'+str(source/'include'),'-c',str(cap/'kernels/cuda/hc_check_rng.cu'),'-o',str(build/'rng.o')],
          ['nvcc','--shared','--cudart=shared',str(build/'contract.o'),str(build/'rng.o'),'-o',str(build/'libhc-check-rng.so')]]
for sanitized in (False,True):
    flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else [];suffix='asan' if sanitized else 'ordinary'
    commands.append(['cc',*common,*flags,str(cap/'src/cuda_hc_check_rng_contract.c'),str(cap/'tests/test_hc_check_rng_contract.c'),'-o',str(build/('contract-'+suffix))])
    commands.append(['cc',*common,*flags,str(cap/'tests/cuda_hc_check_rng_equal_input.c'),'-L'+str(build),'-lhc-check-rng',
                     '-L/usr/local/cuda/lib64','-lcudart','-Wl,-rpath,'+str(build),'-Wl,-rpath,/usr/local/cuda/lib64','-o',str(build/('equal-input-'+suffix))])
for argv in commands:
    code=subprocess.run(argv).returncode;print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
    if code:sys.exit(code)
""".replace('CAP_VALUE',repr(str(CAP))).replace('SOURCE_VALUE',repr(str(SOURCE))).replace('BUILD_VALUE',repr(str(BUILD)))
    def arm(name,argv,gpu):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,SOURCE,proof,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),
                   gpu=gpu,budget_mib=6144,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Private RNG qualification failed: '+name)
    arm('build',['python3','-B','-c',body],False)
    record['candidate_artifacts_sha256']={p.name:digest(p) for p in BUILD.iterdir() if p.is_file()}
    for suffix in ('ordinary','asan'):arm('cpu-contract-'+suffix,[str(BUILD/('contract-'+suffix))],False)
    fixtures=OUT/'original-fixtures'
    arm('original-private-rng',['python3','-B',str(CAP/'tools/tensorfold-v061/probe-hc-check-rng.py'),
        '--original-root',str(BASE),'--library',str(BUILD/'libhc-check-rng.so'),'--output',str(fixtures),'--frozen-fixtures',str(FROZEN)],True)
    report=json.loads((fixtures/'result.json').read_text())
    if report['exit_code'] or not report['all_fields_exact'] or (report['cases_count'],report['packing_count'],report['frozen_fields_count'])!=(64,6,10):raise RuntimeError('Private RNG/input coverage differs')
    record.update(rng_fields_exact=64,counter_transitions_exact=64,packing_fields_exact=6,frozen_original_fields_exact=10,
                  fixture_report_sha256=digest(fixtures/'result.json'))
    command=[str(BUILD/'equal-input-ordinary'),str(fixtures)]
    arm('equal-input-ordinary',command,True);arm('equal-input-asan',[str(BUILD/'equal-input-asan'),str(fixtures)],True)
    for tool in ('memcheck','initcheck','racecheck','synccheck'):arm('equal-input-'+tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99']+command,True)
    for name,v in report['fixture_manifest'].items():
        if digest(fixtures/name)!=v['sha256'] or (fixtures/name).stat().st_size!=v['bytes']:raise RuntimeError('Actual fixture changed: '+name)
    record.update(fixture_files_verified=len(report['fixture_manifest']),all_fields_exact=True,exit_code=0)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canon=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canon(before['Mounts'])!=canon(after['Mounts']):raise RuntimeError('Reference mounts changed')
        for source in (CAP,BASE,SOURCE):
            for name,h in json.loads((source/'source-manifest.json').read_text()).items():
                if digest(source/name)!=h:raise RuntimeError('Immutable source changed after qualification: '+name)
        if qualified:
            for name,h in qualified['artifacts_sha256'].items():
                if digest(QUALIFIED/name)!=h:raise RuntimeError('Qualified artifact changed: '+name)
        for name,h in record.get('candidate_artifacts_sha256',{}).items():
            if digest(BUILD/name)!=h:raise RuntimeError('Candidate artifact changed: '+name)
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(sources_and_artifacts_preserved=True,reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
