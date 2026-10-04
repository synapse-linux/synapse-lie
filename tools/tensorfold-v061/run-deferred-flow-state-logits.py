# SPDX-License-Identifier: MIT
"""Qualify the complete deferred/shared/in-place/final-readout candidate against all original128K logits and equivalent state frontiers."""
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
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules/801f56ba21ff5eba'
COMPILED=ROOT/'builds/native-deferred-flow-qualification-r2/source'
BUILD=ROOT/'builds/native-deferred-flow-qualification-r2/cuda'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
PRIOR=ROOT/'evidence/tensorfold-ar-controls-r1'
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('native_parity_observer',COMPILED/'tools/spark-run.py')
r=module('native_parity_runner',COMPILED/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Read-only original-weight full BF16 logits for all256 outputs, committed prefill state and equivalent late decode state; diagnostic waits only, no performance or complete execution acceptance',
        'production_files_changed':0,'exit_code':125,'errors':[],'arms':[],'serial_arm_order':['native','original-v061']}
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
    if len(runtime)!=200:raise RuntimeError('Qualified production coverage differs')
    record['compiled_runtime_files_identical']=len(runtime)
    qualified=json.loads((ROOT/'evidence/native-deferred-flow-qualification-r2/result.json').read_text())
    if qualified['exit_code'] or qualified['compiled_source']!=str(COMPILED) or len(qualified['arms'])!=28 or any(v['exit_code'] for v in qualified['arms']):raise RuntimeError('HC loader CPU/GPU qualification is incomplete')
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified corrected artifact changed: '+name)
    if qualified.get('runtime_changes')!=['CMakeLists.txt', 'include/lie/cuda_attn_layer.h', 'include/lie/cuda_head.h', 'include/lie/cuda_linear_layer.h', 'include/lie/cuda_ple.h', 'include/lie/cuda_qwen_graph.h', 'src/cuda_attn_layer.c', 'src/cuda_attn_layer_contract.c', 'src/cuda_head.c', 'src/cuda_linear_contract.c', 'src/cuda_linear_layer.c', 'src/cuda_ple.c', 'src/cuda_ple_contract.c', 'src/cuda_qwen_graph.c', 'src/cuda_qwen_graph_contract.c', 'src/cuda_qwen_graph_internal.h'] or qualified.get('production_files_verified')!=200 or not qualified.get('reactive_runtime_preserved') or not qualified.get('deferred_graph_guards_qualified'):raise RuntimeError('Qualified deferred-flow production/guard scope differs')
    record['qualified_runtime_changes']=qualified['runtime_changes'];record['reactive_runtime_preserved']=True;record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    if hashlib.sha256((COMPILED/'source-manifest.json').read_bytes()).hexdigest()!=qualified['compiled_source_manifest_sha256']:raise RuntimeError('Qualified source binding differs')
    record['compiled_source_manifest_sha256']=qualified['compiled_source_manifest_sha256']
    original_record=json.loads((PRIOR/'result.json').read_text())
    if original_record['exit_code']:raise RuntimeError('Retained original AR control failed')
    original_path=PRIOR/'128k-c17-embedded.jsonl'
    retained=[json.loads(line) for line in original_path.read_text().splitlines()]
    retained_trials=[row for row in retained if row.get('event')=='trial']
    if not retained_trials or any(row.get('draft') is not False for row in retained_trials):raise RuntimeError('Retained control is not AR')
    expected=retained_trials[0]['requests'][0]['ids']
    if len(expected)!=256 or any(row['requests'][0]['ids']!=expected for row in retained_trials):raise RuntimeError('Retained AR output changed')
    record.update(compiled_source_manifest_sha256=qualified['compiled_source_manifest_sha256'],qualified_artifacts_sha256=qualified['artifacts_sha256'],compiled_source=str(COMPILED),prefill_upmix_model_selected=None)
    if not qualified.get('actual_selfcheck_passed') or qualified.get('original_selfcheck_fields_exact')!=47 or qualified.get('guard_cases_passed')!=60 or not qualified.get('process_device_cache_passed') or not qualified.get('original_numerical_kernels_preserved'):
        raise RuntimeError('Original HC private check/guard gate is incomplete')
    record['retained_ar_jsonl_sha256']=hashlib.sha256(original_path.read_bytes()).hexdigest()
    data=(PRIOR/'131072.tokens').read_bytes()
    ids=[int(word) for word in data.split()];size=131072
    if len(ids)!=size:raise RuntimeError('Physical prompt length differs')
    tokens=OUT/'prompt.tokens';tokens.write_bytes(data)
    record.update(physical_prompt_tokens=size,prompt_file_sha256=hashlib.sha256(data).hexdigest(),output_tokens=256,context_capacity=262144,chunk_limit=2048,kv_bits=8,concurrency=1,native_io_workers=16,drafts=False,sampling_backend='device')
    record['native_executable_sha256']=qualified['artifacts_sha256']['synapse-lie-bench']
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    free=os.statvfs(ROOT);record['free_disk_bytes_before']=free.f_bavail*free.f_frsize
    if record['free_disk_bytes_before']<12*1024**3:raise RuntimeError('Insufficient persistent evidence space')
    observer_build=ROOT/'builds'/a.attempt;observer_build.mkdir(exist_ok=False)
    for directory in ('native-activations','original-activations'):(OUT/directory).mkdir()
    build_body="""import hashlib,json,shlex,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);source=Path(SOURCE_VALUE);qualified=Path(BUILD_VALUE);out=Path(OBSERVER_VALUE)
commands=[]
for filename,name in [('tools/cuda-bench.c','bench'),('tests/cuda_deferred_flow_state_logits_capture.c','capture')]:
    origin=source if name=='bench' else cap
    commands.append(['cc','-O1','-g','-Wall','-Wextra','-Werror','-std=gnu17','-UNDEBUG','-fsanitize=address,undefined','-fno-omit-frame-pointer','-I'+str(source/'include'),'-I/usr/local/cuda/include','-c',str(origin/filename),'-o',str(out/(name+'.o'))])
def expanded(items):
    for item in items:
        if item.startswith('@'):yield from expanded(shlex.split((qualified/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((qualified/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
link=[];i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(out/'test-cuda-state-logits-capture')]);i+=2;continue
    if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.extend([str(out/'bench.o'),str(out/'capture.o')])
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(qualified/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(qualified/item))
    else:link.append(item)
    i+=1
link.extend(['-fsanitize=address,undefined','-Wl,--wrap=lie_cuda_qwen_state_resolve','-Wl,--wrap=lie_cuda_gdn_guard_enqueue','-Wl,--wrap=lie_cuda_sampling_enqueue','-Wl,--wrap=lie_cuda_qwen_graph_create','-Wl,--wrap=lie_cuda_qwen_graph_close','-Wl,--wrap=lie_cuda_linear_layer_deferred_enqueue','-Wl,--wrap=lie_cuda_attn_layer_deferred_enqueue','-Wl,--wrap=lie_cuda_head_readout_enqueue'])
commands.append(link)
for argv in commands:
    code=subprocess.run(argv).returncode
    print(json.dumps({'command':argv,'exit_code':code}),flush=True)
    if code:sys.exit(code)
""".replace('SOURCE_VALUE',repr(str(COMPILED))).replace('CAP_VALUE',repr(str(CAP))).replace('BUILD_VALUE',repr(str(BUILD))).replace('OBSERVER_VALUE',repr(str(observer_build)))
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,COMPILED,BUILD,MODEL.parents[1])]+[(str(OUT),str(OUT),True),(str(observer_build),str(observer_build),True),(str(CACHE),str(CACHE),True)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2','LIE_STATE_LOGITS_CAPTURE_DIR':str(OUT/'native-activations'),'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    proof=OUT/'observer-build';proof.mkdir()
    code=r.run(ROOT,COMPILED,proof,['python3','-B','-c',build_body],mounts=mounts,env=dict(env,CUDA_VISIBLE_DEVICES=''),gpu=False,budget_mib=4096,timeout=1800,lease_fd=fd)
    record['arms'].append({'name':'observer-build','exit_code':code});save('result.json',record)
    if code:raise RuntimeError('State/logits observer build failed')
    executable=observer_build/'test-cuda-state-logits-capture';record['observer_executable_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest()
    native=[str(executable),'--model',str(MODEL),'--tokens',str(tokens),'--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048','--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','16','--memory-budget-mib','112640','--timeout','1800','--warmups','0','--repetitions','1','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
    original=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-state-logits.py'),'--adapter-root',str(COMPILED),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT)]
    record.update(prefill_state_frontier=131072,decode_input_frontier=131326,decode_cache_frontier=131327,
                  captured_logit_vectors=256,pending_last_recurrent_row_excluded=True,timings_usable=False)
    for name,argv in (('native',native),('original-v061',original)):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,COMPILED,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Native/original state/logits capture arm failed: '+name)
    native_root=OUT/'native-activations';original_root=OUT/'original-activations'
    created=json.loads((native_root/'hc-created.json').read_text());final=json.loads((native_root/'hc-final.json').read_text())
    for observation in (created,final):
        if observation.get('passed')!=1 or observation.get('checked')!=1 or observation.get('mismatch') or observation.get('backend_failed'):raise RuntimeError('Model owner did not select qualified original HC upmix')
    if created['upmix_submissions']!=0 or final['upmix_submissions']!=6144:raise RuntimeError('Original HC prompt model dispatch count differs')
    record.update(prefill_upmix_model_selected=True,model_fusion_activation_qualified=True,upmix_submissions=6144,
                  hc_created_report_sha256=hashlib.sha256((native_root/'hc-created.json').read_bytes()).hexdigest(),
                  hc_final_report_sha256=hashlib.sha256((native_root/'hc-final.json').read_bytes()).hexdigest())

    wn_created=json.loads((native_root/'write-norm-created.json').read_text())
    deferred=json.loads((native_root/'deferred-flow.json').read_text())
    if deferred!={'linear_calls':11484,'attention_calls':3828,'incoming_branches':14674,'no_logits_readouts':63,'expected_window_count':319,'all_expected_selections':True}:
        raise RuntimeError('Actual deferred/no-logits model selections differ')
    record['deferred_flow_selections']=deferred
    record['deferred_flow_report_sha256']=hashlib.sha256((native_root/'deferred-flow.json').read_bytes()).hexdigest()
    wn_final=json.loads((native_root/'write-norm-final.json').read_text())
    for observation in (wn_created,wn_final):
        if observation.get('passed')!=1 or observation.get('checked')!=1 or observation.get('mismatch') or observation.get('backend_failed'):
            raise RuntimeError('Model owner did not select qualified original HC write/norm')
    if wn_created['write_norm_submissions']!=0 or wn_final['write_norm_submissions']!=6144:
        raise RuntimeError('Original HC write/norm model dispatch count differs')
    record.update(prefill_write_norm_model_selected=True,write_norm_submissions=6144,
        write_norm_created_report_sha256=hashlib.sha256((native_root/'write-norm-created.json').read_bytes()).hexdigest(),
        write_norm_final_report_sha256=hashlib.sha256((native_root/'write-norm-final.json').read_bytes()).hexdigest())

    names=set(p.name for p in original_root.glob('*.bin'))
    expected_names={f'logits-{i:03d}.bin' for i in range(256)}
    for kind in ('prefill','decode-input'):
        for layer in range(48):
            if layer%4!=3:
                for field in ('recurrent','conv'):expected_names.add(f'{kind}-layer-{layer:02d}-{field}.bin')
    for kind in ('prefill','decode'):
        for layer in range(3,48,4):
            for field in ('k','v','ks','vs','ikc','pooled'):expected_names.add(f'{kind}-layer-{layer:02d}-{field}.bin')
        expected_names.update({kind+'-ple-tail.bin',kind+'-history.bin'})
    if names!=expected_names or len(names)!=548:raise RuntimeError('Original computed field coverage differs')
    native_names=set(p.name for p in native_root.glob('*.bin'))
    samples={f'sample-{i:03d}.bin' for i in range(256)}
    if native_names!=names|samples:raise RuntimeError('Native computed field coverage differs')
    fields=[];manifest={}
    for name in sorted(names):
        left=native_root/name;right=original_root/name
        if left.stat().st_size!=right.stat().st_size or not left.stat().st_size:raise RuntimeError('Field sizes differ: '+name)
        hashes=[hashlib.sha256(),hashlib.sha256()];first=None;total=0
        with left.open('rb') as ln,right.open('rb') as rn:
            while True:
                a0=ln.read(1024*1024);a1=rn.read(1024*1024)
                if not a0:break
                if len(a0)!=len(a1):raise RuntimeError('Field changed while comparing: '+name)
                hashes[0].update(a0);hashes[1].update(a1)
                if first is None and a0!=a1:first=total+next(i for i,(x,y) in enumerate(zip(a0,a1)) if x!=y)
                total+=len(a0)
        if total!=left.stat().st_size:raise RuntimeError('Field changed size while comparing: '+name)
        row={'name':name,'bytes':total,'exact':first is None,'first_byte_mismatch':first,
             'native_sha256':hashes[0].hexdigest(),'original_sha256':hashes[1].hexdigest()}
        if row['exact']!=(row['native_sha256']==row['original_sha256']):raise RuntimeError('Hash and byte witnesses disagree')
        fields.append(row)
        for side in ('native','original'):manifest[side+'-activations/'+name]=row[side+'_sha256']
    save('field-comparison.json',{'scope':'Exact raw computed GPU bytes; host physical history is represented as lossless signed64 IDs in both witnesses. Full prompt cache prefix and complete pools, decode cache append and equivalent previous-row-folded GDN input. Last pending original recurrent candidate is excluded.',
         'fields':fields,'all_fields_exact':all(row['exact'] for row in fields),'byte_equality_gate':True,'timings_usable':False})
    n=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
    oq=json.loads((OUT/'original.json').read_text())['requests'][0]
    nq=[row for row in n if row.get('event')=='request']
    if n[-1].get('exit_code')!=0 or len(nq)!=1 or nq[0]['outcome'] or nq[0]['outputs']!=256 or oq['outputs']!=256:raise RuntimeError('Observed complete request did not finish')
    selected=[]
    for index in range(256):
        path=native_root/f'sample-{index:03d}.bin';raw=path.read_bytes()
        if len(raw)!=8:raise RuntimeError('Device sampling result size differs')
        token,status=struct.unpack('<iI',raw)
        if status or not 0<=token<248320:raise RuntimeError('Native numerical sampling status failed')
        selected.append(token);manifest['native-activations/'+path.name]=hashlib.sha256(raw).hexdigest()
    exact_outputs=nq[0]['ids']==oq['ids']==selected==expected
    save('output-comparison.json',{'native_ids':nq[0]['ids'],'original_ids':oq['ids'],'device_selected_ids':selected,
                                 'retained_ids':expected,'exact':exact_outputs,'count':256})
    save('activation-manifest.json',manifest)
    record.update(all_fields_exact=all(row['exact'] for row in fields),fields_compared=len(fields),
                  exact_fields=sum(row['exact'] for row in fields),captured_bytes=sum(row['bytes'] for row in fields)*2+2048,
                  all256_outputs_equal=exact_outputs,all256_logits_equal=all(row['exact'] for row in fields if row['name'].startswith('logits-')))
    if hashlib.sha256(executable.read_bytes()).hexdigest()!=record['observer_executable_sha256']:raise RuntimeError('Observer executable changed')
    if not record['all_fields_exact']:raise RuntimeError('Actual state/logits fields differ; numerical parity remains open')
    if not exact_outputs:raise RuntimeError('Full output witness differs')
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
        for source in (CAP,BASE,COMPILED):
            manifest=json.loads((source/'source-manifest.json').read_text())
            for name,digest in manifest.items():
                if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Immutable source changed after capture: '+name)
        for name,digest in record.get('qualified_artifacts_sha256',{}).items():
            if hashlib.sha256((BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified artifact changed after capture: '+name)
        record['sources_and_qualified_artifacts_preserved']=True
        if hashlib.sha256((COMPILED/'source-manifest.json').read_bytes()).hexdigest()!=record.get('compiled_source_manifest_sha256'):raise RuntimeError('Compiled source manifest changed after model run')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
