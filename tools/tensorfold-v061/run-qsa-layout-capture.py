# SPDX-License-Identifier: MIT
"""Capture current original/native QSA final-row intermediates at 128K on dedicated .158."""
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
p.set_defaults(workload='128k')
a=p.parse_args()
for name in (a.capsule,a.attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules/801f56ba21ff5eba'
COMPILED=ROOT/'capsules/6c592c7d38d9b314'
BUILD=ROOT/'builds/native-qsa-layout-r1/cuda'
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
        'scope':'Read-only original-weight QSA final-row intermediates at 128K; diagnostic waits only, no performance or whole-model numerical acceptance',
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
    qualified=json.loads((ROOT/'evidence/native-qsa-layout-r1/result.json').read_text())
    if qualified['exit_code'] or qualified['capsule']!=str(COMPILED) or len(qualified['arms'])!=20 or any(v['exit_code'] for v in qualified['arms']):raise RuntimeError('Original-layout QSA CPU/GPU qualification is incomplete')
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified corrected artifact changed: '+name)
    if qualified.get('production_changes')!=['kernels/cuda/qsa_score.cu'] or qualified.get('production_files_unchanged')!=178 or not qualified.get('reactive_runtime_preserved'):raise RuntimeError('Qualified QSA layout production scope differs')
    capture=json.loads((ROOT/'evidence/native-qmm-frontier-r1/result.json').read_text())
    if capture['exit_code'] or not capture['all_fields_exact'] or capture['computed_fields_compared']!=1534 or capture['position']!=161 or not capture.get('native_matches_original_control') or not capture.get('all_ple_projection_weights_exact') or not capture.get('ple_projection_dispatch_equal') or not capture.get('preceding_frontier_trace',{}).get('all_fields_exact'):raise RuntimeError('Corrected decode/frontier parity gate is incomplete')
    record['inherited_gate_scope']='Prior short-context selected decode/frontier and prefill gates apply to unchanged runtime; new QSA scoring is separately compared to current-original cubin through 1M synthetic positions'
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
    record['native_executable_sha256']=qualified['artifacts_sha256']['synapse-lie-bench']
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    observer_build=ROOT/'builds'/a.attempt;observer_build.mkdir(exist_ok=False)
    for directory in ('native-activations','original-activations'):(OUT/directory).mkdir()
    build_body="""import hashlib,json,shlex,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);qualified=Path(BUILD_VALUE);out=Path(OBSERVER_VALUE)
commands=[]
for filename,name in [('tools/cuda-bench.c','bench'),('tests/cuda_qsa_capture.c','capture')]:
    commands.append(['cc','-O3','-std=gnu17','-UNDEBUG','-I'+str(cap/'include'),'-I/usr/local/cuda/include','-c',str(cap/filename),'-o',str(out/(name+'.o'))])
def expanded(items):
    for item in items:
        if item.startswith('@'):yield from expanded(shlex.split((qualified/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((qualified/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
link=[];i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(out/'test-cuda-qsa-capture')]);i+=2;continue
    if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.extend([str(out/'bench.o'),str(out/'capture.o')])
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(qualified/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(qualified/item))
    else:link.append(item)
    i+=1
link.extend(['-Wl,--wrap=lie_cuda_qsa_score_guarded_enqueue','-Wl,--wrap=lie_cuda_qsa_select_guarded_enqueue'])
commands.append(link)
for argv in commands:
    code=subprocess.run(argv).returncode
    print(json.dumps({'command':argv,'exit_code':code}),flush=True)
    if code:sys.exit(code)
""".replace('CAP_VALUE',repr(str(CAP))).replace('BUILD_VALUE',repr(str(BUILD))).replace('OBSERVER_VALUE',repr(str(observer_build)))
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,BUILD,MODEL.parents[1])]+[(str(OUT),str(OUT),True),(str(observer_build),str(observer_build),True),(str(CACHE),str(CACHE),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2','LIE_QSA_CAPTURE_DIR':str(OUT/'native-activations')}
    proof=OUT/'observer-build';proof.mkdir()
    code=r.run(ROOT,CAP,proof,['python3','-B','-c',build_body],mounts=mounts,env=dict(env,CUDA_VISIBLE_DEVICES=''),gpu=False,budget_mib=4096,timeout=1800,lease_fd=fd)
    record['arms'].append({'name':'observer-build','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('QSA observer build failed')
    executable=observer_build/'test-cuda-qsa-capture';record['observer_executable_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest()
    native=[str(executable),'--model',str(MODEL),'--tokens',str(tokens),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048','--output-tokens','1','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--timeout','1800','--warmups','0','--repetitions','1','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
    original=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-qsa.py'),'--adapter-root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT)]
    record.update(output_tokens=1,captured_prompt_position=131071,captured_attention_layers=12)
    for name,argv in (('native',native),('original-v061',original)):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Native/original QSA capture arm failed: '+name)
    fields=[]
    for layer in range(12):
        for field in ('query','pooled','scores','ids','count','sparse'):
            name=f'layer-{layer:02d}-{field}.bin';left=(OUT/'native-activations'/name).read_bytes();right=(OUT/'original-activations'/name).read_bytes()
            if len(left)!=len(right):raise RuntimeError('Field sizes differ: '+name)
            fields.append({'layer':layer,'field':field,'bytes':len(left),'exact':left==right,'first_byte_mismatch':next((i for i,(x,y) in enumerate(zip(left,right)) if x!=y),None),'native_sha256':hashlib.sha256(left).hexdigest(),'original_sha256':hashlib.sha256(right).hexdigest()})
        for field in ('pool-status','row-status','select-status'):
            if (OUT/'native-activations'/f'layer-{layer:02d}-{field}.bin').read_bytes()!=bytes(4):raise RuntimeError('Native QSA fault: '+field)
    save('field-comparison.json',{'scope':'Actual final-row 128K QSA query, full consumed pooled prefix, F32 scores and selection; byte equality only, no tolerance','fields':fields,'all_fields_exact':all(row['exact'] for row in fields)})
    n=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
    oq=json.loads((OUT/'original.json').read_text())['requests'][0]
    nq=[row for row in n if row.get('event')=='request']
    if n[-1].get('exit_code')!=0 or len(nq)!=1 or nq[0]['outcome'] or nq[0]['outputs']!=1 or oq['outputs']!=1:raise RuntimeError('Prefill observer request did not complete')
    record['all_fields_exact']=all(row['exact'] for row in fields);record['fields_compared']=len(fields)
    record['first_output_equal']=nq[0]['ids']==oq['ids']
    save('output-comparison.json',{'native_ids':nq[0]['ids'],'original_ids':oq['ids'],'exact':record['first_output_equal']})
    if hashlib.sha256(executable.read_bytes()).hexdigest()!=record['observer_executable_sha256']:raise RuntimeError('Observer executable changed')
    if not record['all_fields_exact']:raise RuntimeError('Actual long-context QSA fields differ; numerical parity remains open')
    if not record['first_output_equal']:raise RuntimeError('First output differs in captured prefill')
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
