# SPDX-License-Identifier: MIT
"""Run a read-only original GPU capture and compare the owned native capture."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt','native-attempt'):
    p.add_argument('--'+key,required=True)
p.add_argument('--version',choices=('v0.3.6.3','v0.6.1'),required=True)
p.add_argument('--early-full',action='store_true',help='Capture every row of the first eight HCs and first three DeltaNet stages')
a=p.parse_args()
for name in (a.capsule,a.attempt,a.native_attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules'/('83a3df4992267f92' if a.version=='v0.3.6.3' else '801f56ba21ff5eba')
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
NATIVE=ROOT/'evidence'/a.native_attempt
PRIOR=ROOT/'evidence/native-forward-diagnostic-r2'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE=ROOT/'cache'/('tensorfold-path-r1' if a.version=='v0.3.6.3' else 'tensorfold-v061-baseline-r1')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('original_forward_observer',CAP/'tools/spark-run.py')
r=module('original_forward_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'version':a.version,'source_root':str(BASE),'native_attempt':str(NATIVE),
        'scope':'Original GPU64-token AR prefill capture with unchanged numerical functions; scalar/hash comparisons of GPU data only, no CPU model forward or performance qualification',
        'exit_code':125,'errors':[],'arms':[]}
record['early_full_hc']=8 if a.early_full else 2
record['early_full_gdn']=3 if a.early_full else 1
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    record['source_capsules']={}
    for cap in (CAP,BASE):
        manifest_name='SOURCE-MANIFEST.json' if cap.name=='83a3df4992267f92' else 'source-manifest.json'
        manifest=json.loads((cap/manifest_name).read_text())
        for name,digest in manifest.items():
            if hashlib.sha256((cap/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
        record['source_capsules'][cap.name]=len(manifest)
    native_record=json.loads((NATIVE/'result.json').read_text())
    if native_record['exit_code']:raise RuntimeError('Native GPU capture did not complete')
    for key,default in (('early_full_hc',2),('early_full_gdn',1)):
        if native_record.get(key,default)!=record[key]:raise RuntimeError('Native/original capture geometry differs: '+key)
    native_files=json.loads((NATIVE/'activation-manifest.json').read_text())
    if len(native_files)!=1394:raise RuntimeError('Unexpected native activation count')
    for name,digest in native_files.items():
        if hashlib.sha256((NATIVE/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Native GPU capture changed: '+name)
    record['native_capture_files_verified']=len(native_files)
    if json.loads((PRIOR/'result.json').read_text())['exit_code']:raise RuntimeError('Retained original GPU capture did not complete')
    prior_files=json.loads((PRIOR/'activation-manifest.json').read_text())
    for name,digest in prior_files.items():
        if hashlib.sha256((PRIOR/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Retained GPU capture changed: '+name)
    record['retained_capture_files_verified']=len(prior_files)
    data=(NATIVE/'prose.tokens').read_bytes();(OUT/'prose.tokens').write_bytes(data)
    if data!=(PRIOR/'prose.tokens').read_bytes():raise RuntimeError('Physical input differs')
    record['prose.tokens_sha256']=hashlib.sha256(data).hexdigest()
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    (OUT/'original-activations').mkdir()
    mounts=[(str(CAP),str(CAP),False),(str(BASE),str(BASE),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1',
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    argv=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-forward.py'),'--adapter-root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),'--version',a.version]
    if a.early_full:argv.append('--early-full')
    proof=OUT/'original';proof.mkdir()
    code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
    record['arms'].append({'name':'original','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('Original forward capture failed')
    files={str(q.relative_to(OUT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in (OUT/'original-activations').glob('*') if q.is_file()}
    if len(files)!=(1394 if a.version=='v0.3.6.3' else 1297):raise RuntimeError('Unexpected original capture count')
    save('activation-manifest.json',files);record['original_activation_files']=len(files)
    record['native_comparison']={}
    for name,digest in files.items():
        native_name='native-activations/'+Path(name).name
        if native_name not in native_files:raise RuntimeError('Missing native field: '+native_name)
        record['native_comparison'][Path(name).name]={'exact':digest==native_files[native_name],'original_sha256':digest,'native_sha256':native_files[native_name]}
    save('native-comparison.json',record['native_comparison'])
    record['all_native_fields_exact']=all(v['exact'] for v in record['native_comparison'].values())
    record['native_exact_fields']=sum(v['exact'] for v in record['native_comparison'].values())
    if a.version=='v0.3.6.3':
        record['retained_original_comparison']={};record['retained_last_row_fields']=[]
        for name,digest in prior_files.items():
            actual=files[name]
            if a.early_full and Path(name).name.startswith(tuple(f'hc-{i:03d}-' for i in range(2,8))):
                fresh=(OUT/name).read_bytes();old_size=(PRIOR/name).stat().st_size
                if len(fresh)!=64*old_size:raise RuntimeError('Expanded original HC capture shape differs')
                actual=hashlib.sha256(fresh[-old_size:]).hexdigest();record['retained_last_row_fields'].append(name)
            record['retained_original_comparison'][name]=actual==digest
        save('retained-original-comparison.json',record['retained_original_comparison'])
        record['all_retained_original_fields_exact']=all(record['retained_original_comparison'].values())
        if not record['all_retained_original_fields_exact']:raise RuntimeError('Fresh original capture differs from retained original values')
    record['first_gdn_comparison']={name:v for name,v in record['native_comparison'].items() if name.startswith('gdn-000-')}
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
brief={key:value for key,value in record.items() if key not in ('native_comparison','retained_original_comparison')}
print(json.dumps(brief),flush=True);raise SystemExit(record['exit_code'])
