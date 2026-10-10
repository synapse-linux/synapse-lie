# SPDX-License-Identifier: MIT
"""Observe the first native/current-original decode MoE and its writeback."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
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
COMPILED=ROOT/'capsules/923c0991fb3c05ce'
PRIOR=ROOT/'evidence/native-parity-prose-r1'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds/native-moe-policy-r2/cuda'
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


o=module('decode_logits_observer',CAP/'tools/spark-run.py')
r=module('decode_logits_runner',CAP/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Native and unchanged original v0.6.1 first AR decode MoE/writeback at position65 after one identical generated token; GPU diagnostic only, no full sequence/performance qualification',
        'position':65,'ordinal':1,'exit_code':125,'errors':[],'arms':[]}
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
    runtime=[name for name in manifests[COMPILED.name] if name.startswith(('src/','include/','kernels/')) or name=='tools/cuda-bench.c']
    policy_changes={
        'src/cuda_qwen_graph_contract.c':[
            ('    *a=(lie_cuda_moe_args){', '    /* Complete v0.6.1 multi-dispatch uses grouped BF16 experts for base-model\n     * rounds as well as prompt passes. HC/GDN/QMM retain their own mode. */\n    *a=(lie_cuda_moe_args){'),
            ('.prefill=b->mode,.stream=b->stream}};', '.prefill=1,.stream=b->stream}};')],
        'src/cuda_linear_contract.c':[(' || h->prefill!=v->plan.prefill','')],
        'src/cuda_attn_layer_contract.c':[(' || h->prefill!=v->plan.prefill','')],
    }
    for name in runtime:
        if name in policy_changes:
            expected=(COMPILED/name).read_text()
            for old,new in policy_changes[name]:
                if expected.count(old)!=1:raise RuntimeError('Unexpected original policy source: '+name)
                expected=expected.replace(old,new)
            if (CAP/name).read_text()!=expected:raise RuntimeError('Runtime changes exceed explicit MoE dispatch/validation policy: '+name)
        elif manifests[CAP.name].get(name)!=manifests[COMPILED.name][name]:raise RuntimeError('Other qualified native runtime source changed: '+name)
    record['compiled_runtime_files_identical']=len(runtime)-len(policy_changes)
    record['explicit_runtime_policy_changes']=list(policy_changes)
    qualified=json.loads((ROOT/'evidence/native-moe-policy-r2/result.json').read_text())
    if qualified['exit_code'] or qualified['capsule']!=str(CAP) or len(qualified['arms'])!=7 or any(v['exit_code'] for v in qualified['arms']):raise RuntimeError('Independent mode CPU/GPU qualification is incomplete')
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified executable changed: '+name)
    record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    old_cmake=(COMPILED/'CMakeLists.txt').read_text()
    expected_cmake=old_cmake.replace('-Wl,--wrap=lie_cuda_gdn_guard_enqueue)',
        '-Wl,--wrap=lie_cuda_gdn_guard_enqueue -Wl,--wrap=lie_cuda_moe_pairs_guard_enqueue -Wl,--wrap=lie_cuda_hc_writeback_guard_enqueue)')
    if old_cmake==expected_cmake or (CAP/'CMakeLists.txt').read_text()!=expected_cmake:raise RuntimeError('CMake changes extend beyond diagnostic symbol wrapping')
    record['cmake_change']='Diagnostic target interposition only; production targets unchanged'
    prior_decode=ROOT/'evidence/native-first-decode-r1'
    prior_record=json.loads((prior_decode/'result.json').read_text())
    if prior_record['exit_code']:raise RuntimeError('Retained first-decode capture failed')
    prior_files=json.loads((prior_decode/'activation-manifest.json').read_text())
    if len(prior_files)!=1774:raise RuntimeError('Retained first-decode capture count differs')
    for name,digest in prior_files.items():
        if hashlib.sha256((prior_decode/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Retained first-decode capture changed: '+name)
    record['retained_decode_capture_files_verified']=len(prior_files)
    for name,field in (('native-forward-norm-r1','all_fields_exact'),('original-forward-norm-v061-r1','all_native_fields_exact')):
        previous=json.loads((ROOT/'evidence'/name/'result.json').read_text())
        if previous['exit_code'] or not previous[field]:raise RuntimeError('Complete prefill parity gate failed')
    previous=json.loads((PRIOR/'result.json').read_text())
    if previous['exit_code']!=125 or [arm['exit_code'] for arm in previous['arms']]!=[0,0]:raise RuntimeError('Expected retained completed numerical arms with quality failure')
    references={}
    for name in ('native','original'):
        path=PRIOR/(name+'.jsonl');data=path.read_bytes()
        rows=[json.loads(line) for line in data.decode().splitlines()]
        requests=[row for row in rows if row.get('event')=='request'] if name=='native' else [row['requests'][0] for row in rows if row.get('event')=='trial']
        if len(requests)!=6 or any(len(row['ids'])!=256 or row['ids']!=requests[0]['ids'] for row in requests):raise RuntimeError('Retained current-version output is not deterministic')
        references[name]=requests[0]['ids'];record.setdefault('retained_jsonl_sha256',{})[name]=hashlib.sha256(data).hexdigest()
    first=next((i for i,(left,right) in enumerate(zip(references['native'],references['original'])) if left!=right),None)
    if first!=20:raise RuntimeError('Current first divergence differs from selected diagnostic')
    data=(ROOT/'evidence/native-forward-norm-r1/prose.tokens').read_bytes()
    if len(data.split())!=64 or data!=(PRIOR/'prompt.tokens').read_bytes():raise RuntimeError('Physical prompt differs')
    (OUT/'prose.tokens').write_bytes(data);record['prompt_sha256']=hashlib.sha256(data).hexdigest()
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,MODEL.parents[1])]+[(str(path),str(path),True) for path in (BUILD,OUT,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1',
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    b=BUILD
    destination=OUT/'native-activations';destination.mkdir();(OUT/'original-activations').mkdir()
    native=[str(b/'test-cuda-forward-capture'),'--model',str(MODEL),'--tokens',str(OUT/'prose.tokens'),'--output',str(OUT/'native.jsonl'),
            '--context','262144','--chunk','2048','--output-tokens','2','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640',
            '--warmups','0','--repetitions','1','--temperature','1','--top-k','20','--top-p','.95','--seed','1234','--sampling','host']
    original=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-decode.py'),'--adapter-root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),'--moe']
    for name,argv,gpu in (('native',native,True),('original-v061',original,True)):
        arm_env=dict(env)
        if name=='native':arm_env.update(LIE_LOGITS_CAPTURE_POSITION='65',LIE_CAPTURE_FIRST_DECODE='1',LIE_CAPTURE_MOE='1',LIE_ACTIVATIONS_DIR=str(destination))
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=arm_env,gpu=gpu,budget_mib=112640 if gpu else 4096,timeout=1800,lease_fd=fd,
                   thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Logits diagnostic arm failed: '+name)
    log=[json.loads(line) for line in (OUT/'native/command.log').read_text().splitlines() if line.startswith('{')]
    counts=[row for row in log if row.get('event')=='capture_counts']
    if counts!=[{'event':'capture_counts','hc':194,'ple':2,'gdn':72,'position':65,'vocab':248320}]:raise RuntimeError('Native selected stage counts differ')
    record['counts']=counts[0]
    metadata=[row for row in log if row.get('event')=='moe_capture']
    if len(metadata)!=1 or metadata[0].get('expert_prefill')!=1 or metadata[0].get('y_dtype')!='bf16':raise RuntimeError('Corrected native expert arithmetic metadata differs')
    record['moe_dispatch']=metadata[0]
    wb_metadata=[row for row in log if row.get('event')=='moe_writeback_capture']
    if len(wb_metadata)!=1 or wb_metadata[0].get('y_f32')!=0:raise RuntimeError('Corrected native writeback datatype differs')
    nrows=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
    n=[row for row in nrows if row.get('event')=='request']
    original=json.loads((OUT/'original.json').read_text());q=original['requests']
    if nrows[-1].get('exit_code')!=0 or len(n)!=1 or len(q)!=1 or n[0]['outcome'] or original['draft'] is not False:raise RuntimeError('Invalid completed diagnostic requests')
    nids,oids=n[0]['ids'],q[0]['ids']
    if len(nids)!=2 or len(oids)!=2 or nids[:1]!=oids[:1]:raise RuntimeError('Input history differs before selected logits')
    for name,actual in (('native',nids),('original',oids)):
        if actual!=references[name][:2]:raise RuntimeError('Diagnostic alters sampled output: '+name)
    record['captured_prefixes_reproduce_current_controls']=True
    record['output_ids']={'native':nids,'original_v061':oids}
    left=(destination/'logits.bf16').read_bytes();right=(OUT/'original-activations/logits.bf16').read_bytes()
    if len(left)!=496640 or len(right)!=len(left):raise RuntimeError('Selected logits capture shape/count differs')
    decode=lambda raw:[struct.unpack('<f',struct.pack('<I',word[0]<<16))[0] for word in struct.iter_unpack('<H',raw)]
    x,y=decode(left),decode(right)
    if not all(math.isfinite(v) for v in x+y):raise RuntimeError('Captured logits are not finite')
    diffs=[abs(xx-yy) for xx,yy in zip(x,y)]
    comparison={'elements':248320,'exact_elements':sum(left[i:i+2]==right[i:i+2] for i in range(0,len(left),2)),'exact':left==right,
                'max_abs':max(diffs),'rms':math.sqrt(math.fsum(d*d for d in diffs)/len(diffs)),
                'native_sha256':hashlib.sha256(left).hexdigest(),'original_sha256':hashlib.sha256(right).hexdigest(),
                'selected_tokens':[{'token':token,'native':x[token],'original':y[token]} for token in sorted(set((nids[1],oids[1])))],
                'native_top20':sorted(range(len(x)),key=lambda i:(-x[i],i))[:20],
                'original_top20':sorted(range(len(y)),key=lambda i:(-y[i],i))[:20]}
    save('logits-comparison.json',comparison);record['logits_comparison']=comparison
    native_files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in destination.iterdir() if path.is_file()}
    original_files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (OUT/'original-activations').iterdir() if path.is_file()}
    if len(native_files)!=897 or native_files.keys()!=original_files.keys():raise RuntimeError('Decode computed-field capture count differs')
    comparisons={}
    for name in sorted(native_files):
        xraw=(destination/name).read_bytes();yraw=(OUT/'original-activations'/name).read_bytes()
        if len(xraw)!=len(yraw):raise RuntimeError('Decode field shapes differ: '+name)
        width=2 if name.endswith('.bf16') else 4
        item={'elements':len(xraw)//width,'exact_elements':sum(xraw[i:i+width]==yraw[i:i+width] for i in range(0,len(xraw),width)),
              'exact':xraw==yraw,'native_sha256':native_files[name],'original_sha256':original_files[name]}
        if xraw!=yraw:
            decode_field=decode if width==2 else lambda raw:[word[0] for word in struct.iter_unpack('<i' if name.endswith('.i32') else '<f',raw)]
            xx,yy=decode_field(xraw),decode_field(yraw)
            if all(math.isfinite(v) for v in xx+yy):
                error=[abs(left-right) for left,right in zip(xx,yy)]
                item.update(max_abs=max(error),rms=math.sqrt(math.fsum(v*v for v in error)/len(error)))
            else:item['nonfinite']=True
        comparisons[name]=item
    record['retained_decode_fields_preserved']={}
    for name,digest in prior_files.items():
        actual=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
        record['retained_decode_fields_preserved'][name]=actual==digest
    record['retained_decode_changed_fields']=sum(not value for value in record['retained_decode_fields_preserved'].values())
    record['retained_decode_field_count']=len(prior_files)
    save('retained-decode-comparison.json',record.pop('retained_decode_fields_preserved'))
    record['all_retained_decode_fields_preserved']=record['retained_decode_changed_fields']==0
    record['historical_decode_comparison_scope']='Historical wrong-dispatch witnesses retained; corrected policy can change native fields. Fresh unchanged v0.6.1 remains authority.'
    moe_order=('moe-000-x.bf16','moe-000-logits.f32','moe-000-picks.i32','moe-000-weights.f32','moe-000-act.bf16','moe-000-y.bf16',
               'moe-wb-000-h.bf16','moe-wb-000-inject.bf16','moe-wb-000-hout.bf16','moe-wb-000-pss.f32')
    record['moe_comparison']={name:comparisons[name] for name in moe_order}
    record['first_nonexact_moe_field']=next((name for name in moe_order if not comparisons[name]['exact']),None)
    save('activation-comparison.json',comparisons)
    save('activation-manifest.json',{str(Path(directory)/name):digest for directory,files in (('native-activations',native_files),('original-activations',original_files)) for name,digest in files.items()})
    record['computed_fields_compared']=len(comparisons);record['exact_fields']=sum(v['exact'] for v in comparisons.values())
    record['all_fields_exact']=all(v['exact'] for v in comparisons.values())
    order=('h','pss','normed','act','act_sums','inject','mixed','mix_sums')
    hc=sorted((name for name in comparisons if name.startswith('hc-')),key=lambda name:(int(name.split('-')[1]),order.index(name.split('-',2)[2].rsplit('.',1)[0])))
    record['first_nonexact_hc']=next((name for name in hc if not comparisons[name]['exact']),None)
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
