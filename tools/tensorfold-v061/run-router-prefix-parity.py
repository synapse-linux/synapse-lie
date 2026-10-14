# SPDX-License-Identifier: MIT
"""Verify restored router arithmetic on the actual4K original/native prefill frontier on dedicated .158, no timing gate."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import struct
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt'):p.add_argument('--'+key,required=True)
a=p.parse_args()
for name in (a.capsule,a.attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba';COMPILED=ROOT/'builds/native-router-qualification-r1/source'
QUALIFIED=ROOT/'builds/native-router-qualification-r1/cuda';CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('prefix_observer',COMPILED/'tools/spark-run.py');r=module('prefix_runner',COMPILED/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Read-only two-chunk4K prefix observations after original router instruction restoration; actual4096-token qualified prompt prefix, native ASan/UBSan observer, actual device-selected EOS; only qualified router arithmetic changed, no performance gate',
        'exit_code':125,'errors':[],'arms':[],'production_files_changed':1,'compiled_runtime_files_identical':178,
        'physical_prompt_tokens':4096,'context_capacity':262144,'chunk_limit':2048,'output_tokens':1,
        'drafts':False,'kv_bits':8,'concurrency':1,'native_io_workers':64,'sampling_backend':'device'}
before=None
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    for source in (CAP,COMPILED,BASE):
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,digest in manifest.items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('source_files_verified',{})[source.name]=len(manifest)
    gate=json.loads((ROOT/'evidence/native-router-qualification-r1/result.json').read_text())
    if gate['exit_code'] or gate['compiled_source']!=str(COMPILED) or gate['runtime_changes']!=['kernels/cuda/moe.cu'] or len(gate['arms'])!=13 or any(arm['exit_code'] for arm in gate['arms']):raise RuntimeError('Qualified native source/layout gate is incomplete')
    for name,digest in gate['artifacts_sha256'].items():
        if hashlib.sha256((QUALIFIED/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified binary changed: '+name)
    record['qualified_artifacts_sha256']=gate['artifacts_sha256']
    witness=ROOT/'evidence/native-qsa-capture-r2/result.json'
    failed=json.loads(witness.read_text())
    if failed['exit_code']!=125 or failed['all_fields_exact'] or failed['fields_compared']!=72:raise RuntimeError('Long-context failure must remain explicitly retained')
    record['preceding_128k_gate']={'sha256':hashlib.sha256(witness.read_bytes()).hexdigest(),'exit_code':125,'accepted':False}
    prompt=ROOT/'evidence/tensorfold-ar-controls-r1/131072.tokens'
    ids=prompt.read_text().split()
    if len(ids)!=131072:raise RuntimeError('Qualified physical128K prompt differs')
    tokens=OUT/'prompt.tokens';tokens.write_text(' '.join(ids[:4096])+'\n')
    record['prompt_file_sha256']=hashlib.sha256(tokens.read_bytes()).hexdigest()
    record['retained_128k_prompt_sha256']=hashlib.sha256(prompt.read_bytes()).hexdigest()
    if o.reference_processes() or o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU/reference already active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    BUILD.mkdir(exist_ok=False)
    for directory in ('native-activations','original-activations'):(OUT/directory).mkdir()
    build_body="""import json,shlex,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);source=Path(SOURCE_VALUE);qualified=Path(QUALIFIED_VALUE);out=Path(BUILD_VALUE)
commands=[]
for filename,name in [('tools/cuda-bench.c','bench'),('tests/cuda_qsa_prefix_capture.c','capture')]:
    origin=source if name=='bench' else cap
    commands.append(['cc','-O1','-g','-std=gnu17','-UNDEBUG','-fsanitize=address,undefined','-fno-omit-frame-pointer','-I'+str(source/'include'),'-I/usr/local/cuda/include','-c',str(origin/filename),'-o',str(out/(name+'.o'))])
def expanded(items):
    for item in items:
        if item.startswith('@'):yield from expanded(shlex.split((qualified/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((qualified/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
link=[];i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(out/'test-cuda-qsa-prefix-capture')]);i+=2;continue
    if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.extend([str(out/'bench.o'),str(out/'capture.o')])
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(qualified/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(qualified/item))
    else:link.append(item)
    i+=1
link.extend(['-fsanitize=address,undefined'])
for name in ('lie_cuda_attn_prep_guard_enqueue','lie_cuda_qsa_score_guarded_enqueue','lie_cuda_attention_enqueue','lie_cuda_hc_guard_enqueue','lie_cuda_gdn_block_guard_enqueue_summed','lie_cuda_gdn_guard_enqueue','lie_cuda_sampling_enqueue','lie_cuda_moe_pairs_guard_enqueue','lie_cuda_hc_writeback_guard_enqueue'):
    link.append('-Wl,--wrap='+name)
commands.append(link)
for argv in commands:
    code=subprocess.run(argv).returncode;print(json.dumps({'command':argv,'exit_code':code}),flush=True)
    if code:sys.exit(code)
""".replace('CAP_VALUE',repr(str(CAP))).replace('SOURCE_VALUE',repr(str(COMPILED))).replace('QUALIFIED_VALUE',repr(str(QUALIFIED))).replace('BUILD_VALUE',repr(str(BUILD)))
    mounts=[(str(path),str(path),False) for path in (CAP,COMPILED,BASE,QUALIFIED,MODEL.parents[1])]+[(str(path),str(path),True) for path in (OUT,BUILD,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2',
         'TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384',
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2',
         'LIE_QSA_PREFIX_CAPTURE_DIR':str(OUT/'native-activations'),'LIE_FULL_PREFIX_CAPTURE':'1','ASAN_OPTIONS':'abort_on_error=1:detect_leaks=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    proof=OUT/'observer-build';proof.mkdir()
    code=r.run(ROOT,COMPILED,proof,['python3','-B','-c',build_body],mounts=mounts,env=dict(env,CUDA_VISIBLE_DEVICES=''),gpu=False,budget_mib=4096,timeout=1800,lease_fd=fd)
    record['arms'].append({'name':'observer-build','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('Read-only ASan observer build failed')
    executable=BUILD/'test-cuda-qsa-prefix-capture';record['observer_executable_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest()
    native=[str(executable),'--model',str(MODEL),'--tokens',str(tokens),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048',
            '--output-tokens','1','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--timeout','1800',
            '--warmups','0','--repetitions','1','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
    original=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-qsa-prefix.py'),'--adapter-root',str(COMPILED),
              '--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT)]
    for name,argv in (('native-asan',native),('original-v061',original)):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,COMPILED,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Read-only numerical arm failed: '+name)
    fields=[];manifest={}
    for right in sorted((OUT/'original-activations').glob('*.bin')):
        left=OUT/'native-activations'/right.name;x=left.read_bytes();y=right.read_bytes()
        if len(x)!=len(y):raise RuntimeError('Field sizes differ: '+right.name)
        first=None if x==y else next(i for i,(v,w) in enumerate(zip(x,y)) if v!=w)
        fields.append({'name':right.name,'bytes':len(x),'exact':x==y,'first_byte_mismatch':first,
                       'native_sha256':hashlib.sha256(x).hexdigest(),'original_sha256':hashlib.sha256(y).hexdigest()})
        for path,data in ((left,x),(right,y)):manifest[str(path.relative_to(OUT))]=hashlib.sha256(data).hexdigest()
    for path in sorted((OUT/'native-activations').glob('*-status.bin')):
        data=path.read_bytes()
        if data!=bytes(4):raise RuntimeError('Native numerical guard failed: '+path.name)
        manifest[str(path.relative_to(OUT))]=hashlib.sha256(data).hexdigest()
    save('activation-manifest.json',manifest);record['activation_files_verified']=len(manifest)
    save('field-comparison.json',{'scope':'Actual4K prefix, byte equality only; observer waits excluded from performance evidence',
                                  'fields':fields,'all_fields_exact':all(row['exact'] for row in fields)})
    n=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
    nr=[row for row in n if row.get('event')=='request'];oq=json.loads((OUT/'original.json').read_text())['requests'][0]
    if n[-1].get('exit_code') or len(nr)!=1 or nr[0]['outcome'] or oq['outputs']!=1:raise RuntimeError('Observed model request failed')
    sample_path=OUT/'native-activations/sampling-000-result.bin'
    sample_data=sample_path.read_bytes()
    if len(sample_data)!=8:raise RuntimeError('Native sampling witness shape differs')
    selected,status=struct.unpack('<iI',sample_data)
    if status:raise RuntimeError('Native sampling witness has a numerical fault')
    manifest[str(sample_path.relative_to(OUT))]=hashlib.sha256(sample_data).hexdigest();save('activation-manifest.json',manifest)
    record['native_selected_ids']=[selected];record['native_visible_ids']=nr[0]['ids'];record['original_selected_ids']=oq['ids']
    record['activation_files_verified']=len(manifest)
    record['first_output_equal']=[selected]==oq['ids'];record['all_fields_exact']=all(row['exact'] for row in fields);record['fields_compared']=len(fields)
    save('output-comparison.json',{'native_selected_ids':[selected],'native_visible_ids':nr[0]['ids'],'original_selected_ids':oq['ids'],'native_sampling_status':status,'exact':record['first_output_equal']})
    if hashlib.sha256(executable.read_bytes()).hexdigest()!=record['observer_executable_sha256']:raise RuntimeError('Observer binary changed')
    if not record['all_fields_exact']:raise RuntimeError('Actual4K prefix fields differ; numerical conversion gate remains open')
    if not record['first_output_equal']:raise RuntimeError('First observed output differs')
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
            canonical=lambda values:sorted(json.dumps(v,sort_keys=True,separators=(',',':')) for v in values)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
