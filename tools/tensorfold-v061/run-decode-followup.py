# SPDX-License-Identifier: MIT
"""Observe a selected native/current-original AR decode and committed GDN frontier."""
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
p.add_argument('--position',type=int,default=66,choices=range(65,162))
p.add_argument('--build-attempt',help='Reuse a completed observer build with identical production/capture sources and verified artifact hash')
p.add_argument('--qualification-attempt',help='Use a completed one-file QMM policy qualification and its bound source capsule')
p.add_argument('--second-state',action='store_true')
p.add_argument('--trace-frontier',action='store_true')
p.add_argument('--ple-intermediates',action='store_true')
p.add_argument('--ple-weights',action='store_true')
a=p.parse_args()
if a.trace_frontier and not a.second_state:p.error('--trace-frontier requires --second-state')
selected=a.position-64
state_layer=1 if a.second_state else 0
for name in (a.capsule,a.attempt,*([a.build_attempt] if a.build_attempt else []),*([a.qualification_attempt] if a.qualification_attempt else [])):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule
BASE=ROOT/'capsules/801f56ba21ff5eba'
QUALIFICATION=ROOT/'evidence'/(a.qualification_attempt or 'native-moe-policy-r2')
qualified=json.loads((QUALIFICATION/'result.json').read_text())
COMPILED=Path(qualified['capsule'])
if COMPILED.parent!=ROOT/'capsules':raise RuntimeError('Unexpected qualification capsule path')
BUILD_SUBDIR='cuda' if a.build_attempt==a.qualification_attempt and a.qualification_attempt else 'release'
PRIOR=ROOT/'evidence/native-moe-parity-prose-r1'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/(a.build_attempt or a.attempt)
if not a.build_attempt:BUILD.mkdir(exist_ok=False)
QUALIFIED_BUILD=ROOT/'builds'/QUALIFICATION.name/'cuda'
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
        'scope':'Native and unchanged original v0.6.1 selected AR decode plus committed GDN frontier; GPU diagnostic only, no full output/performance acceptance',
        'position':a.position,'ordinal':selected,'state_linear_layer':state_layer,'exit_code':125,'errors':[],'arms':[]}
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
    if any(manifests[CAP.name].get(name)!=manifests[COMPILED.name][name] for name in runtime):raise RuntimeError('Qualified corrected production runtime changed')
    record['compiled_runtime_files_identical']=len(runtime)
    if a.build_attempt:
        previous_build=json.loads((ROOT/'evidence'/a.build_attempt/'result.json').read_text())
        if previous_build['exit_code'] or any(v['exit_code'] for v in previous_build['arms']):raise RuntimeError('Reused diagnostic build/capture is not complete')
        build_source=Path(previous_build['capsule'])
        if build_source.parent!=ROOT/'capsules':raise RuntimeError('Unexpected reused source path')
        source_manifest=json.loads((build_source/'source-manifest.json').read_text())
        for name,digest in source_manifest.items():
            if hashlib.sha256((build_source/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Reused source changed: '+name)
        for name in (*runtime,'tests/cuda_forward_capture.c'):
            if manifests[CAP.name].get(name)!=source_manifest[name]:raise RuntimeError('Reused diagnostic compiled source differs: '+name)
        executable=BUILD/BUILD_SUBDIR/'test-cuda-forward-capture'
        if hashlib.sha256(executable.read_bytes()).hexdigest()!=previous_build['artifacts_sha256']['test-cuda-forward-capture']:raise RuntimeError('Reused diagnostic executable changed')
        record['reused_build']={'attempt':a.build_attempt,'build_subdir':BUILD_SUBDIR,'capsule':str(build_source),'compiled_files_identical':len(runtime)+1,'executable_sha256':previous_build['artifacts_sha256']['test-cuda-forward-capture']}

    if a.qualification_attempt:
        if qualified.get('production_changes')!=['src/cuda_qmm_contract.c'] or qualified.get('production_runtime_files')!=179 or qualified.get('production_files_unchanged')!=178 or not qualified.get('reactive_runtime_preserved'):raise RuntimeError('QMM policy qualification has unexpected production scope')
    if qualified['exit_code'] or qualified['capsule']!=str(COMPILED) or len(qualified['arms'])!=(10 if a.qualification_attempt else 7) or any(v['exit_code'] for v in qualified['arms']):raise RuntimeError('Corrected runtime CPU/GPU qualification is incomplete')
    for name,digest in qualified['artifacts_sha256'].items():
        if hashlib.sha256((QUALIFIED_BUILD/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Qualified prior artifact changed: '+name)
    record['qualified_prior_artifacts_sha256']=qualified['artifacts_sha256']
    record['build_change']='Read-only selected-position observers; production runtime identical to '+QUALIFICATION.name
    record['qualification_attempt']=QUALIFICATION.name
    prior_decode=ROOT/'evidence/native-moe-decode-r2'
    prior_record=json.loads((prior_decode/'result.json').read_text())
    if prior_record['exit_code'] or not prior_record['all_fields_exact'] or prior_record['computed_fields_compared']!=897:raise RuntimeError('Retained first-decode capture failed')
    prior_files=json.loads((prior_decode/'activation-manifest.json').read_text())
    if len(prior_files)!=1794:raise RuntimeError('Retained first-decode capture count differs')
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
    if first!=97:raise RuntimeError('Current first divergence differs from selected diagnostic')
    data=(ROOT/'evidence/native-forward-norm-r1/prose.tokens').read_bytes()
    if len(data.split())!=64 or data!=(PRIOR/'prompt.tokens').read_bytes():raise RuntimeError('Physical prompt differs')
    (OUT/'prose.tokens').write_bytes(data);record['prompt_sha256']=hashlib.sha256(data).hexdigest()
    if o.reference_processes():raise RuntimeError('Reference is active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients already active')
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,MODEL.parents[1])]+[(str(BUILD),str(BUILD),not bool(a.build_attempt))]+[(str(path),str(path),True) for path in (OUT,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1',
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    b=BUILD/BUILD_SUBDIR
    commands=[['cmake','-S',str(CAP),'-B',str(b),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
              ['cmake','--build',str(b),'--parallel','2','--target','test-cuda-forward-capture']]
    body='import json,subprocess,sys\ncommands='+repr(commands)+'\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n'
    destination=OUT/'native-activations';destination.mkdir();(OUT/'original-activations').mkdir()
    if a.trace_frontier:
        (OUT/'native-frontier').mkdir();(OUT/'original-frontier').mkdir()
    native=[str(b/'test-cuda-forward-capture'),'--model',str(MODEL),'--tokens',str(OUT/'prose.tokens'),'--output',str(OUT/'native.jsonl'),
            '--context','262144','--chunk','2048','--output-tokens',str(selected+1),'--concurrency','1','--kv-bits','8','--io-workers','16','--memory-budget-mib','112640',
            '--warmups','0','--repetitions','1','--temperature','1','--top-k','20','--top-p','.95','--seed','1234','--sampling','host']
    original=['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-decode.py'),'--adapter-root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),'--moe','--position',str(a.position),'--recurrent','--all-moe']
    if a.second_state:original.append('--second-state')
    if a.trace_frontier:original.append('--trace-frontier')
    if a.ple_intermediates:original.append('--ple-intermediates')
    if a.ple_weights:original.append('--ple-weights')
    jobs=[] if a.build_attempt else [('build',['python3','-B','-c',body],False)]
    jobs.extend([('native',native,True),('original-v061',original,True)])
    for name,argv,gpu in jobs:
        arm_env=dict(env)
        if name=='native':arm_env.update(LIE_LOGITS_CAPTURE_POSITION=str(a.position),LIE_CAPTURE_FIRST_DECODE='1',LIE_CAPTURE_MOE='1',LIE_CAPTURE_ALL_MOE='1',LIE_CAPTURE_GDN_REPLAY='1',LIE_ACTIVATIONS_DIR=str(destination))
        if name=='native' and a.second_state:arm_env['LIE_CAPTURE_SECOND_GDN_STATE']='1'
        if name=='native' and a.trace_frontier:arm_env['LIE_FRONTIER_TRACE_DIR']=str(OUT/'native-frontier')
        if name=='native' and a.ple_intermediates:arm_env['LIE_CAPTURE_PLE_INTERMEDIATES']='1'
        if name=='native' and a.ple_weights:arm_env['LIE_CAPTURE_PLE_WEIGHTS']='1'
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=arm_env,gpu=gpu,budget_mib=112640 if gpu else 8192,timeout=1800,lease_fd=fd,
                   thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Logits diagnostic arm failed: '+name)
    log=[json.loads(line) for line in (OUT/'native/command.log').read_text().splitlines() if line.startswith('{')]
    counts=[row for row in log if row.get('event')=='capture_counts']
    if counts!=[{'event':'capture_counts','hc':(selected+1)*97,'ple':selected+1,'gdn':(selected+1)*36,'position':a.position,'vocab':248320}]:raise RuntimeError('Native selected stage counts differ')
    record['counts']=counts[0]
    metadata=[row for row in log if row.get('event')=='moe_capture']
    if len(metadata)!=48 or any(v.get('expert_prefill')!=1 or v.get('y_dtype')!='bf16' or v.get('ordinal')!=selected*48+i for i,v in enumerate(metadata)):raise RuntimeError('Corrected native expert arithmetic metadata differs')
    record['moe_dispatch']=metadata
    wb_metadata=[row for row in log if row.get('event')=='moe_writeback_capture']
    if len(wb_metadata)!=48 or any(v.get('y_f32')!=0 for v in wb_metadata):raise RuntimeError('Corrected native writeback datatype differs')
    nrows=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
    n=[row for row in nrows if row.get('event')=='request']
    original=json.loads((OUT/'original.json').read_text());q=original['requests']
    if nrows[-1].get('exit_code')!=0 or len(n)!=1 or len(q)!=1 or n[0]['outcome'] or original['draft'] is not False:raise RuntimeError('Invalid completed diagnostic requests')
    nids,oids=n[0]['ids'],q[0]['ids']
    if len(nids)!=selected+1 or len(oids)!=selected+1 or nids[:selected]!=oids[:selected]:raise RuntimeError('Input history differs before selected logits')
    for name,actual in (('native',nids),('original',oids)):
        expected=references['original' if name=='native' and a.qualification_attempt else name][:selected+1]
        if actual!=expected:raise RuntimeError('Diagnostic differs from bound output control: '+name)
    record['captured_prefixes_reproduce_current_controls']=not bool(a.qualification_attempt)
    record['native_matches_original_control']=nids==references['original'][:selected+1]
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
                'selected_tokens':[{'token':token,'native':x[token],'original':y[token]} for token in sorted(set((nids[selected],oids[selected])))],
                'native_top20':sorted(range(len(x)),key=lambda i:(-x[i],i))[:20],
                'original_top20':sorted(range(len(y)),key=lambda i:(-y[i],i))[:20]}
    save('logits-comparison.json',comparison);record['logits_comparison']=comparison
    native_files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in destination.iterdir() if path.is_file()}
    original_files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (OUT/'original-activations').iterdir() if path.is_file()}
    if len(native_files)!=1513+15*bool(a.ple_intermediates)+6*bool(a.ple_weights) or native_files.keys()!=original_files.keys():raise RuntimeError('Decode computed-field capture count differs')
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
    if a.position==65 and not a.qualification_attempt:
        preserved={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest for name,digest in prior_files.items()}
        save('retained-first-decode-comparison.json',preserved)
        if not all(preserved.values()):raise RuntimeError('Expanded observers changed the previously qualified first decode')
        record['all_retained_first_decode_fields_preserved']=True
    record['selected_gdn_committed_frontier_comparison']={name:comparisons[name] for name in (f'gdn-{state_layer:03d}-{field}' for field in ('state-in.f32','conv-in.bf16','k.f32','v.bf16','g.f32','beta.f32'))}
    record['first_nonexact_gdn_field']=next((name for name in comparisons if name.startswith('gdn-') and not comparisons[name]['exact']),None)
    record['artifacts_sha256']={'test-cuda-forward-capture':hashlib.sha256((b/'test-cuda-forward-capture').read_bytes()).hexdigest()}
    original_log=(OUT/'original-v061/command.log').read_text().splitlines()
    if a.ple_weights:
        dispatch={}
        for backend,lines in (('native',log),('original',[json.loads(line) for line in original_log if line.startswith('{')])):
            rows=[row for row in lines if row.get('event')=='ple_projection_capture']
            if len(rows)!=2:raise RuntimeError('Missing PLE projection dispatch: '+backend)
            dispatch[backend]=rows
        weights={name:comparisons[name] for name in (f'ple-000-{projection}-{field}' for projection in ('key','value') for field in ('words.i32','scales.bf16','biases.bf16'))}
        record['ple_projection_weights']=weights
        record['ple_projection_dispatch']=dispatch
        record['all_ple_projection_weights_exact']=all(v['exact'] for v in weights.values())
        record['ple_projection_dispatch_equal']=dispatch['native']==dispatch['original']
    state_metadata=[json.loads(line) for line in original_log if line.startswith('{') and json.loads(line).get('event')=='gdn_state_capture']
    if len(state_metadata)!=1 or state_metadata[0]['position']!=a.position or state_metadata[0]['pending_fold']!=(selected>1) or state_metadata[0].get('linear_layer')!=state_layer:raise RuntimeError('Original committed frontier observation differs')
    record['original_state_frontier']=state_metadata[0]
    moe_order=tuple(f'{kind}-{layer:03d}-{field}' for layer in range(48)
                    for kind,fields in (('moe',('x.bf16','logits.f32','picks.i32','weights.f32','act.bf16','y.bf16')),
                                        ('moe-wb',('h.bf16','inject.bf16','hout.bf16','pss.f32'))) for field in fields)
    record['moe_comparison']={name:comparisons[name] for name in moe_order}
    record['first_nonexact_moe_field']=next((name for name in moe_order if not comparisons[name]['exact']),None)
    ple_order=tuple('ple-000-'+field for field in ('before.bf16','words.i32','scales.bf16','biases.bf16',
                    'nk.f32','nq.f32','nc.f32','cw.bf16','tail.bf16','x.bf16','xs.f32','keys.bf16',
                    'values.bf16','gated.bf16','pss.f32','nrow.bf16','after.bf16'))
    if a.ple_intermediates:
        record['ple_intermediates_comparison']={name:comparisons[name] for name in ple_order}
        record['first_nonexact_ple_field']=next((name for name in ple_order if not comparisons[name]['exact']),None)
    save('activation-comparison.json',comparisons)
    save('activation-manifest.json',{str(Path(directory)/name):digest for directory,files in (('native-activations',native_files),('original-activations',original_files)) for name,digest in files.items()})
    if a.trace_frontier:
        traced={};trace_manifest={}
        fields=('state-in.f32','conv-in.bf16','projection.bf16','k.f32','v.bf16','g.f32','beta.f32','output.bf16','sums.f32')
        expected={f'prefix-{position:03d}-gdn-001-{field}' for position in range(65,a.position+1) for field in fields}
        for directory in ('native-frontier','original-frontier'):
            actual={path.name for path in (OUT/directory).iterdir() if path.is_file()}
            if actual!=expected:raise RuntimeError('Full preceding-frontier field set differs: '+directory)
        first=None
        for position in range(65,a.position+1):
            for field in fields:
                name=f'prefix-{position:03d}-gdn-001-{field}'
                xraw=(OUT/'native-frontier'/name).read_bytes();yraw=(OUT/'original-frontier'/name).read_bytes()
                if len(xraw)!=len(yraw):raise RuntimeError('Preceding-frontier shape differs: '+name)
                width=2 if field.endswith('.bf16') else 4
                item={'position':position,'field':field,'elements':len(xraw)//width,'exact':xraw==yraw,
                      'native_sha256':hashlib.sha256(xraw).hexdigest(),'original_sha256':hashlib.sha256(yraw).hexdigest()}
                trace_manifest['native-frontier/'+name]=item['native_sha256'];trace_manifest['original-frontier/'+name]=item['original_sha256']
                if not item['exact'] and first is None:
                    first=name;item['exact_elements']=sum(xraw[i:i+width]==yraw[i:i+width] for i in range(0,len(xraw),width))
                    xx=decode(xraw) if width==2 else [v[0] for v in struct.iter_unpack('<f',xraw)]
                    yy=decode(yraw) if width==2 else [v[0] for v in struct.iter_unpack('<f',yraw)]
                    if not all(math.isfinite(v) for v in xx+yy):raise RuntimeError('First changed preceding field is not finite')
                    delta=[abs(left-right) for left,right in zip(xx,yy)]
                    item.update(max_abs=max(delta),rms=math.sqrt(math.fsum(v*v for v in delta)/len(delta)))
                traced[name]=item
        save('frontier-comparison.json',traced);save('frontier-manifest.json',trace_manifest)
        record['preceding_frontier_trace']={'positions':selected,'fields_per_position':len(fields),'fields_compared':len(traced),
                                           'all_fields_exact':all(v['exact'] for v in traced.values()),'first_nonexact_field':first,
                                           'first_nonexact_comparison':traced[first] if first else None,
                                           'scope':'Linear layer1 current-row input after prior accepted-row fold, every decode from65 through selected; no monotonicity assumption'}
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
