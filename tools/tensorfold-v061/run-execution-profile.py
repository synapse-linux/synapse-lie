# SPDX-License-Identifier: MIT
"""Profile the qualified native and complete original paths without changing numerical source."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import statistics
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt'):p.add_argument('--'+key,required=True)
p.add_argument('--workload',choices=('prose','128k'),required=True)
a=p.parse_args()
for name in (a.capsule,a.attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules/801f56ba21ff5eba'
COMPILED=ROOT/'capsules/74eeb7d26da56e10'
BUILD=ROOT/'builds/native-qmm-policy-r1/cuda'
NSYS_ROOT=Path('/opt/nvidia/nsight-systems/2025.3.2')
NSYS=NSYS_ROOT/'target-linux-sbsa-armv8/nsys'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/tensorfold-ar-controls-r1'
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('native_parity_observer',CAP/'tools/spark-run.py')
r=module('native_parity_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Matched CUDA execution diagnostics with full 256-output controls; profiled timings are not throughput acceptance and no numerical source or qualified executable is changed',
        'workload':a.workload,'exit_code':125,'errors':[],'arms':[],'serial_arm_order':['native','original-v061']}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    manifests={}
    for source in (CAP,BASE,COMPILED):
        manifest=json.loads((source/'source-manifest.json').read_text());manifests[source.name]=manifest
        for name,digest in manifest.items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source capsule changed: '+name)
        record.setdefault('source_files_verified',{})[source.name]=len(manifest)
    runtime=[name for name in manifests[COMPILED.name] if name.startswith(('src/','include/','kernels/')) or name in ('CMakeLists.txt','tools/cuda-bench.c')]
    if any(manifests[CAP.name].get(name)!=manifests[COMPILED.name][name] for name in runtime):raise RuntimeError('Qualified native runtime source changed')
    record['compiled_runtime_files_identical']=len(runtime)
    qualified=json.loads((ROOT/'evidence/native-qmm-policy-r1/result.json').read_text())
    if qualified['exit_code'] or qualified['capsule']!=str(COMPILED) or len(qualified['arms'])!=10 or any(v['exit_code'] for v in qualified['arms']):raise RuntimeError('Corrected native CPU/GPU qualification is incomplete')
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified corrected artifact changed: '+name)
    if qualified.get('production_changes')!=['src/cuda_qmm_contract.c'] or qualified.get('production_files_unchanged')!=178 or not qualified.get('reactive_runtime_preserved'):raise RuntimeError('Qualified QMM production scope differs')
    capture=json.loads((ROOT/'evidence/native-qmm-frontier-r1/result.json').read_text())
    if capture['exit_code'] or not capture['all_fields_exact'] or capture['computed_fields_compared']!=1534 or capture['position']!=161 or not capture.get('native_matches_original_control') or not capture.get('all_ple_projection_weights_exact') or not capture.get('ple_projection_dispatch_equal') or not capture.get('preceding_frontier_trace',{}).get('all_fields_exact'):raise RuntimeError('Corrected decode/frontier parity gate is incomplete')
    record['selected_decode_parity_fields']=capture['computed_fields_compared']
    record['selected_decode_position']=capture['position']
    record['preceding_frontier_fields']=capture['preceding_frontier_trace']['fields_compared']
    record['reactive_runtime_preserved']=True
    for name,field in (('native-forward-norm-r1','all_fields_exact'),('original-forward-norm-r1','all_native_fields_exact'),('original-forward-norm-v061-r1','all_native_fields_exact')):
        previous=json.loads((ROOT/'evidence'/name/'result.json').read_text())
        if previous['exit_code'] or not previous[field]:raise RuntimeError('Complete prefill parity gate is not qualified: '+name)
    original_record=json.loads((PRIOR/'result.json').read_text())
    if original_record['exit_code']:raise RuntimeError('Retained original AR control failed')
    original_path=PRIOR/(a.workload+'-c17-embedded.jsonl')
    retained=[json.loads(line) for line in original_path.read_text().splitlines()]
    retained_trials=[row for row in retained if row.get('event')=='trial']
    if not retained_trials or any(row.get('draft') is not False for row in retained_trials):raise RuntimeError('Retained control is not AR')
    expected=retained_trials[0]['requests'][0]['ids']
    if len(expected)!=256 or any(row['requests'][0]['ids']!=expected for row in retained_trials):raise RuntimeError('Retained AR output changed')
    record['retained_ar_jsonl_sha256']=hashlib.sha256(original_path.read_bytes()).hexdigest()
    data=(PRIOR/('prose.tokens' if a.workload=='prose' else '131072.tokens')).read_bytes()
    ids=[int(word) for word in data.split()];size=64 if a.workload=='prose' else 131072
    if len(ids)!=size:raise RuntimeError('Physical prompt length differs')
    tokens=OUT/'prompt.tokens';tokens.write_bytes(data)
    record.update(physical_prompt_tokens=size,prompt_file_sha256=hashlib.sha256(data).hexdigest(),output_tokens=256,context_capacity=262144,chunk_limit=2048,kv_bits=8,concurrency=1,native_io_workers=64,drafts=False,sampling_backend='device')
    if a.workload=='prose' and data!=(ROOT/'evidence/native-forward-norm-r1/prose.tokens').read_bytes():raise RuntimeError('Prose input differs from parity capture')
    executable=BUILD/'synapse-lie-bench';record['native_executable_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest()
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    warmups,repetitions,temp=0,1,'1' if a.workload=='prose' else '0'
    record.update(warmups=warmups,repetitions=repetitions,temperature=float(temp),seed=1234,top_k=20,top_p=.95)
    native=[str(executable),'--model',str(MODEL),'--tokens',str(tokens),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048','--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--timeout','1800','--warmups',str(warmups),'--repetitions',str(repetitions),'--temperature',temp,'--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
    original=['python3','-B',str(CAP/'tools/tensorfold-path-bench.py'),'--root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),'--tokens',str(tokens),'--output',str(OUT/'original.jsonl'),'--engine-version','v0.6.1','--vision','on','--context','262144','--slots','5','--depth','6','--drafts','off','--concurrency','1','--output-tokens','256','--warmups',str(warmups),'--repetitions',str(repetitions),'--temperature',temp,'--top-k','20','--top-p','.95','--seed','1234']
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,BUILD,MODEL.parents[1],NSYS_ROOT)]+[(str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    record['nsys_binary_sha256']=hashlib.sha256(NSYS.read_bytes()).hexdigest()
    inventory=OUT/'profiler-inventory';inventory.mkdir()
    code=r.run(ROOT,CAP,inventory,[str(NSYS),'--version'],mounts=mounts,env=env,gpu=False,budget_mib=4096,timeout=120,lease_fd=fd)
    record['profiler_inventory_exit_code']=code;save('result.json',record)
    if code:raise RuntimeError('Installed read-only profiler is unavailable in pinned runtime')
    for name,command in (('native',native),('original-v061',original)):
        trace=OUT/name/'cuda-trace'
        argv=[str(NSYS),'profile','--sample=none','--cpuctxsw=none','--trace=cuda','--stats=false','--export=sqlite','--force-overwrite=false','--output',str(trace)]+command
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Native/original model arm failed: '+name)
    if hashlib.sha256(NSYS.read_bytes()).hexdigest()!=record['nsys_binary_sha256']:raise RuntimeError('Installed profiler changed')
    for name in ('native','original-v061'):
        for suffix in ('.sqlite','.nsys-rep'):
            trace=OUT/name/('cuda-trace'+suffix)
            if not trace.is_file() or trace.stat().st_size==0:raise RuntimeError('Missing profiler artifact: '+str(trace))
            record.setdefault('traces',[]).append({'path':str(trace),'bytes':trace.stat().st_size,'sha256':hashlib.sha256(trace.read_bytes()).hexdigest()})
    n=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()];original_rows=[json.loads(line) for line in (OUT/'original.jsonl').read_text().splitlines()]
    if n[-1].get('exit_code')!=0 or original_rows[-1].get('exit_code')!=0:raise RuntimeError('Missing successful campaign completion')
    native_runs=[row for row in n if row.get('event')=='run'];original_trials=[row for row in original_rows if row.get('event')=='trial']
    if len(native_runs)!=warmups+repetitions or any(row['status'] or row['mode']!='ar' or row['sampling_backend']!='device' for row in native_runs):raise RuntimeError('Native AR metadata differs')
    if any(row['draft'] is not False or row['temperature']!=float(temp) or row['seed']!=1234 or row['concurrency']!=1 for row in original_trials):raise RuntimeError('Original AR metadata differs')
    nq=[row for row in n if row.get('event')=='request'];oq=[row['requests'][0] for row in original_trials]
    if len(nq)!=warmups+repetitions or len(oq)!=len(nq):raise RuntimeError('Trial count differs')
    if any(row['outcome'] for row in nq):raise RuntimeError('Native request did not finish successfully')
    witnesses=[];legacy_witnesses=[]
    current_expected=oq[0]['ids']
    if any(row['ids']!=current_expected for row in oq):raise RuntimeError('Current original trials are not deterministic')
    for backend,rows in (('native',nq),('original-v061',oq)):
        for i,row in enumerate(rows):
            if row['outputs']!=256 or len(row['ids'])!=256:raise RuntimeError('Complete output length differs')
            mismatch=next((j for j,(left,right) in enumerate(zip(oq[i]['ids'],row['ids'])) if left!=right),None)
            witnesses.append({'backend':backend,'trial':i,'warmup':i<warmups,'outputs':256,'full_ids_equal':row['ids']==oq[i]['ids'],'first_mismatch':mismatch})
            legacy_mismatch=next((j for j,(left,right) in enumerate(zip(expected,row['ids'])) if left!=right),None)
            legacy_witnesses.append({'backend':backend,'trial':i,'warmup':i<warmups,'full_ids_equal':row['ids']==expected,'first_mismatch':legacy_mismatch})
    save('output-comparison.json',{'authority':'Fresh unchanged v0.6.1 paired trials','current_original_ids':current_expected,'witnesses':witnesses,
                                 'historical_reference_only':{'version':'v0.3.6.3','ids':expected,'witnesses':legacy_witnesses}})
    record['full_output_witnesses']=len(witnesses);record['all_full_ids_equal']=all(row['full_ids_equal'] for row in witnesses)
    control=ROOT/'evidence'/('native-qmm-parity-'+a.workload+'-r1')
    accepted=json.loads((control/'result.json').read_text())
    if accepted['exit_code'] or not accepted['all_full_ids_equal'] or accepted['prompt_file_sha256']!=record['prompt_file_sha256']:raise RuntimeError('Saved complete uninstrumented control is not qualified')
    control_ids=json.loads((control/'output-comparison.json').read_text())['current_original_ids']
    record['all_profiled_ids_equal_uninstrumented_control']=all(row['ids']==control_ids for row in nq+oq)
    if not record['all_profiled_ids_equal_uninstrumented_control']:raise RuntimeError('Profiler changed the full output control')
    log=(OUT/'original-v061/command.log').read_text()
    record['original_execution']={
        'multi_decoder_eager':'0 decode graphs captured' in log and ', eager;' in log,
        'prefill_hc_write_norm_fusion':'HC fusion self-check on cuda:0: passed; enabled' in log,
        'prefill_hc_upmix_fusion':'HC upmix self-check on cuda:0: passed; enabled' in log}
    if not all(record['original_execution'].values()):raise RuntimeError('Actual original execution path differs from the qualified control')
    summary={}
    for backend,rows in (('native',nq),('original-v061',oq)):
        values=[]
        for i,row in enumerate(rows):
            pp=row['prompt_tokens']*1e9/row['prefill_to_sample_ns']
            delta=row['last_output_ns']-row['ttft_ns'] if backend=='native' else row['inter_output_ns']
            values.append({'trial':i,'warmup':i<warmups,'prefill_token_s':pp,'decode_token_s':255e9/delta})
        measured=values[warmups:];summary[backend]={'values':values,'prefill_median_token_s':statistics.median(row['prefill_token_s'] for row in measured),'decode_median_token_s':statistics.median(row['decode_token_s'] for row in measured)}
    save('timing-summary.json',{'scope':'Instrumented execution diagnostics only; profiler overhead prevents throughput acceptance',
                               'quality_qualified':record['all_full_ids_equal'],'arms':summary})
    if not record['all_full_ids_equal']:raise RuntimeError('Complete generated sequence differs from current original v0.6.1 AR control')
    if hashlib.sha256(executable.read_bytes()).hexdigest()!=record['native_executable_sha256']:raise RuntimeError('Native executable changed')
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
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
