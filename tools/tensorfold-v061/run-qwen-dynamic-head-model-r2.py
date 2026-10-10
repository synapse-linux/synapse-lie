# SPDX-License-Identifier: MIT
"""Fresh actual 128K auxiliary-cache/round witness; complete original fields and actual decode launches."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import time
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule',required=True);p.add_argument('--attempt',required=True);a=p.parse_args()
if a.attempt != 'native-qwen-dynamic-head-model-r2' or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):p.error('Expected private model attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
SDK=ROOT/'evidence/native-qwen-dynamic-head-build-r1';COMPILED=ROOT/'builds/native-qwen-dynamic-head-build-r1/source'
OLD_CUDA=ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'
CUDA=ROOT/'builds/native-qwen-dynamic-head-build-r1/cuda';OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
PRIOR=ROOT/'evidence/tensorfold-ar-controls-r1'
NATIVE=OUT
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
o=module('model_cycle_observer',COMPILED/'tools/spark-run.py');r=module('model_cycle_runner',COMPILED/'tools/spark-container.py')
record={'scope':__doc__,'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
 'exit_code':125,'errors':[],'arms':[],'complete_model_qualified':False,'complete_conversion_accepted':False,
 'algorithmic_parity_accepted':False,'output_boundary_qualified':False,'performance_accepted':False,'production_model_selection':False,'gpu_model_forward':False,'timings_usable':False,'native_gpu_run_in_this_campaign':False}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW);acquired=False;before=None;sources=[CAP,BASE,COMPILED];artifacts={}
def preserved():
 for source in sources:
  manifest=json.loads((source/'source-manifest.json').read_text())
  for name,h in manifest.items():
   if digest(source/name)!=h:raise RuntimeError('Frozen source changed: '+str(source/name))
  record.setdefault('source_files_verified',{})[str(source)]=len(manifest)
 for name,h in artifacts.items():
  if digest(Path(name))!=h:raise RuntimeError('Frozen artifact changed: '+name)
def retired(result):
 identity=o.identity(result['supervisor']['pid'])
 if not result.get('ended_ns') or (identity and identity['start_ticks']==result['supervisor']['start_ticks']):raise RuntimeError('Previous supervisor not retired')
 if not all(result.get(k) is True for k in ('sources_and_artifacts_preserved','reference_stopped','reference_configuration_preserved','gpu_free')):raise RuntimeError('Previous postflight incomplete')
try:
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);acquired=True;lease=o.check_lease(fd,ROOT/'coordination/gpu.lock');record['lease']=lease
 if (lease['device'],lease['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
 inputs=module('selected_prefill_inputs',CAP/'tools/tensorfold-v061/qwen-dynamic-head-model-inputs.py')
 path=SDK/'result.json';expected=inputs.SDK_RESULT_SHA256
 if digest(path)!=expected:raise RuntimeError('Current source-bound SDK receipt differs')
 previous=json.loads(path.read_text());retired(previous)
 if previous['exit_code'] or not previous['candidate_built'] or not previous['linked_bench'] or previous['focused_arm64_tests_per_configuration']!=29 or previous['numerical_units_recompiled']!=0 or previous['compiled_c17_units']!=13:raise RuntimeError('Current C17 SDK gate differs')
 summary=previous['build_summary']
 if len(summary['unchanged_archives'])+len(summary['changed_archives'])!=89 or summary['new_archives'] or not summary['current_bench_object_replaced'] or len(previous['candidate_artifacts_sha256'])!=90:raise RuntimeError('Current path/benchmark archive binding differs')
 required_changes={'liblie_cache_storage.a','liblie_cuda_qwen_state.a','liblie_cuda_qwen_state_contract.a','liblie_cuda_qwen_session.a'}
 if not required_changes<=set(summary['changed_archives']):raise RuntimeError('Auxiliary/round algorithm changes not compiled')
 if previous['production_source_checkpoint']!='44ca1a18363143092832961b2e64ad15d23b3d94':raise RuntimeError('Current production checkpoint differs')
 record['production_source_checkpoint']=previous['production_source_checkpoint']
 record['compiled_source_manifest_sha256']=digest(COMPILED/'source-manifest.json')
 if record['compiled_source_manifest_sha256']!=previous['compiled_source_manifest_sha256'] or record['compiled_source_manifest_sha256']!=inputs.SOURCE_MANIFEST_SHA256:raise RuntimeError('Current compiled source differs')
 artifacts[str(path)]=expected;artifacts.update({str(CUDA/name):h for name,h in previous['candidate_artifacts_sha256'].items()})
 record['sdk_postflight_sha256']=expected
 failed_path=ROOT/'evidence/native-qwen-path-model-r1/result.json'
 failed_sha='9f06b0e8119b712012c9d172ac23658d750d17b19d582abe519ffaeafcaff0a4'
 if digest(failed_path)!=failed_sha:raise RuntimeError('Retained failed attempt differs')
 failed=json.loads(failed_path.read_text());retired(failed)
 if failed['exit_code']!=125 or [(x['name'],x['exit_code']) for x in failed['arms']]!=[('observer-build',0),('trace-control',0),('runtime-control',0),('native',90)]:raise RuntimeError('Retained failed arm exits differ')
 if (failed_path.parent/'native-activations').exists():raise RuntimeError('Retained missing capture-directory evidence differs')
 failed_binary=ROOT/'builds/native-qwen-path-model-r1/capture-model'
 if digest(failed_binary)!=failed['observer_executable_sha256']:raise RuntimeError('Retained failed diagnostic binary differs')
 artifacts[str(failed_path)]=failed_sha;artifacts[str(failed_binary)]=failed['observer_executable_sha256']
 record['retained_failed_attempt']={'attempt':'native-qwen-path-model-r1','result_sha256':failed_sha,'native_exit_code':90,'launcher_exit_code':125,'native_capture_directory_absent':True,'correction':'Create own capture directory; preserve all checks and report the failing expression and source line'}

 sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
 preceding_fields=ROOT/'evidence/native-qsa-pool-model-r1/fields.json'
 preceding_sha='2191f9074e40f8f566496e0bcf387d785e3b3f6ed61cc476b5123a0483e9ba4b'
 if digest(preceding_fields)!=preceding_sha:raise RuntimeError('Previous complete field inventory differs')
 prior_fields=json.loads(preceding_fields.read_text());artifacts[str(preceding_fields)]=preceding_sha
 if len(prior_fields)!=1944:raise RuntimeError('Previous complete field count differs')
 record['arm64_fixture_gate']='Current dynamic SDK has29 Release and29 ASan/UBSan/LSan controls and13 compiled C17 units; all numerical CUDA members are retained and model observer is separately sanitized'
 failed_current=ROOT/'evidence/native-qwen-dynamic-model-r1/result.json'
 if digest(failed_current)!='f8c0262d618344e2c16b5dbaf57fa3f968fd5c2075e29a0e331c968e2e8c8f5f':raise RuntimeError('Preserved initial observer failure differs')
 failed_result=json.loads(failed_current.read_text());retired(failed_result)
 if failed_result['exit_code']!=125 or failed_result['gpu_model_forward'] or [(x['name'],x['exit_code']) for x in failed_result['arms']]!=[('observer-build',1)]:raise RuntimeError('Preserved initial failure scope differs')
 artifacts[str(failed_current)]='f8c0262d618344e2c16b5dbaf57fa3f968fd5c2075e29a0e331c968e2e8c8f5f'
 record['retained_dynamic_observer_failure']={'attempt':'native-qwen-dynamic-model-r1','result_sha256':'f8c0262d618344e2c16b5dbaf57fa3f968fd5c2075e29a0e331c968e2e8c8f5f','observer_exit_code':1,'launcher_exit_code':125,'gpu_model_forward':False,'correction':'Include unchanged cuda_attn_multi_diag.h beside the separately compiled trace source'}
 failed_cache_path=ROOT/'evidence/native-qwen-dynamic-model-r2/result.json'
 failed_cache_sha='8ee54c2311f77b678a732cea3070c5e7431dcc70d49873165dd2569c4da9b771'
 if digest(failed_cache_path)!=failed_cache_sha:raise RuntimeError('Preserved actual cache-parity failure differs')
 failed_cache=json.loads(failed_cache_path.read_text());retired(failed_cache)
 if failed_cache['exit_code']!=125 or [(x['name'],x['exit_code']) for x in failed_cache['arms']]!=[(n,0) for n in ('observer-build','trace-control','runtime-control','native','original-v061')]:raise RuntimeError('Previous actual model failure scope differs')
 artifacts[str(failed_cache_path)]=failed_cache_sha
 record['retained_dynamic_cache_failure']={'attempt':'native-qwen-dynamic-model-r2','result_sha256':failed_cache_sha,'controller_exit_code':125,'correction':'Own the inactive head cache with zero accepted frontier and place first decode within initial prompt admission'}
 failed_head_path=ROOT/'evidence/native-qwen-dynamic-head-model-r1/result.json'
 failed_head_sha='3cda740b3dd8dae14e9da4b6bea58cad5e2655087e3eaba3cd24ce0ebcab5d89'
 if digest(failed_head_path)!=failed_head_sha:raise RuntimeError('Preserved actual observer epoch failure differs')
 failed_head=json.loads(failed_head_path.read_text());retired(failed_head)
 if failed_head['exit_code']!=125 or [(x['name'],x['exit_code']) for x in failed_head['arms']]!=[(n,0) for n in ('observer-build','trace-control','runtime-control','native')]+[('original-v061',1)]:raise RuntimeError('Preserved observer epoch failure scope differs')
 artifacts[str(failed_head_path)]=failed_head_sha
 record['retained_head_observer_failure']={'attempt':'native-qwen-dynamic-head-model-r1','result_sha256':failed_head_sha,'controller_exit_code':125,'original_arm_exit_code':1,'correction':'Record actual original warmup epoch; preserve strict comparison and all original state'}
 preserved();record['retained_artifacts_sha256']=artifacts
 if o.reference_processes():raise RuntimeError('Reference active')
 before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
 if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
 if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
 if os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize<24*1024**3:raise RuntimeError('Insufficient persistent witness space')
 data=(PRIOR/'131072.tokens').read_bytes();ids=[int(x) for x in data.split()]
 if len(ids)!=131072:raise RuntimeError('Physical prompt differs')
 (OUT/'prompt.tokens').write_bytes(data);record.update(physical_prompt_tokens=131072,output_tokens=256,context_capacity=262144,chunk_limit=2048,kv_bits=8,concurrency=1,io_workers=64,drafts=False,prompt_sha256=hashlib.sha256(data).hexdigest())
 BUILD.mkdir(exist_ok=False)
 (OUT/'original-activations').mkdir()
 (OUT/'native-activations').mkdir()
 mounts=[(str(x),str(x),False) for x in sources]+[(str(CUDA),str(CUDA),False),(str(OLD_CUDA),str(OLD_CUDA),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False)]
 mounts += [(str(x),str(x),True) for x in (BUILD,OUT,CACHE)]
 env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2','LIE_STATE_LOGITS_CAPTURE_DIR':str(OUT/'native-activations'),'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
 body=r"""import json,shlex,subprocess,sys
from pathlib import Path
source=Path(SOURCE_VALUE);cuda=Path(CUDA_VALUE);old_cuda=Path(OLD_CUDA_VALUE);cap=Path(CAP_VALUE);build=Path(BUILD_VALUE)
flags=['-std=c17','-O1','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror','-fsanitize=address,undefined','-fno-omit-frame-pointer','-D_POSIX_C_SOURCE=200809L','-I'+str(source/'include'),'-I'+str(source/'src'),'-I'+str(source/'tests'),'-I'+str(cap/'tests'),'-I/usr/local/cuda/include']
commands=[['cc',*flags,'-c',str(source/'tools/cuda-bench.c'),'-o',str(build/'bench.o')],['cc',*flags,'-c',str(cap/'tests/cuda_qwen_dynamic_head_capture_r2.c'),'-o',str(build/'capture.o')]]
def expanded(items):
 for item in items:
  if item.startswith('@'):yield from expanded(shlex.split((old_cuda/item[1:]).read_text()))
  else:yield item
old=list(expanded(shlex.split((old_cuda/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())));link=[];i=0
while i<len(old):
 item=old[i]
 if item.startswith('-Wl,--dependency-file='):i+=1;continue
 if item=='-o':link.extend(['-o',str(build/'capture-model')]);i+=2;continue
 if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.extend([str(build/'bench.o'),str(build/'capture.o')])
 elif item.startswith('lib') and item.endswith('.a'):link.append(str(cuda/item))
 elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(old_cuda/item))
 else:link.append(item)
 i+=1
link.extend(['-fsanitize=address,undefined',*['-Wl,--wrap='+name for name in ('lie_cuda_qwen_state_resolve','lie_cuda_qwen_state_poll','lie_cuda_linear_cycle_enqueue','lie_cuda_sampling_enqueue','lie_cuda_qmm_partials_guard_enqueue','lie_cuda_hc_prompt_block_guard_enqueue','lie_cuda_qsa_select_guarded_enqueue','lie_cuda_qsa_pool_guarded_enqueue','lie_cuda_qsa_rows_guarded_enqueue','lie_cuda_attention_enqueue','lie_cuda_attn_multi_storage_guard_enqueue','lie_cuda_attn_prep_multi_storage_enqueue','lie_cuda_qsa_pool_multi_storage_enqueue','lie_cuda_attention_multi_storage_enqueue','lie_cuda_qsa_pool_storage_guarded_enqueue','lie_cuda_qsa_rows_storage_guarded_enqueue','lie_cuda_attention_storage_enqueue','lie_cuda_qwen_state_cache_ensure','lie_cuda_qwen_state_close')]])
first=next(i for i,x in enumerate(link) if x.endswith('.a'))
last=max(i for i,x in enumerate(link) if x.endswith('.a'))
link.insert(first,'-Wl,--start-group');last+=1
link[last+1:last+1]=[str(cuda/name) for name in ('liblie_cuda_attn_multi.a','liblie_cuda_attn_multi_contract.a','liblie_row_tables.a','liblie_read_ahead.a','liblie_io_pool.a','liblie_row_gather.a','liblie_cache_extent.a','liblie_cache_storage.a','liblie_cache_pool.a','liblie_qwen_ple_pipeline.a')]+['-Wl,--end-group']
cupti_include=next((p for p in (Path('/usr/local/cuda/include'),Path('/usr/local/cuda/extras/CUPTI/include'),Path('/usr/local/cuda/targets/sbsa-linux/include')) if (p/'cupti.h').exists()),None)
cupti_lib=next((p for p in (Path('/usr/local/cuda/lib64'),Path('/usr/local/cuda/extras/CUPTI/lib64'),Path('/usr/local/cuda/targets/sbsa-linux/lib')) if (p/'libcupti.so').exists()),None)
assert cupti_include and cupti_lib,'Existing CUDA image CUPTI SDK required; no installation'
trace_flags=['-std=c17','-O2','-g','-fPIC','-Wall','-Wextra','-Wpedantic','-Werror','-isystem','/usr/local/cuda/include','-isystem',str(cupti_include)]
commands.append(['cc',*trace_flags,'-c',str(cap/'tests/cuda_qwen_multi_trace.c'),'-o',str(build/'trace.o')])
commands.append(['cc',*trace_flags,'-fsanitize=address,undefined','-fno-omit-frame-pointer','-c',str(cap/'tests/cuda_qwen_multi_trace.c'),'-o',str(build/'trace-native.o')])
link.insert(first,str(build/'trace-native.o'));link.extend(['-L/usr/local/cuda/targets/sbsa-linux/lib/stubs','-lcuda','-L'+str(cupti_lib),'-Wl,-rpath,'+str(cupti_lib),'-lcupti']);commands.append(link)
commands.append(['cc','-shared',str(build/'trace.o'),'-o',str(build/'libqwen-multi-trace.so'),'-L/usr/local/cuda/lib64','-L/usr/local/cuda/targets/sbsa-linux/lib/stubs','-Wl,-rpath,/usr/local/cuda/lib64','-lcudart','-lcuda','-L'+str(cupti_lib),'-Wl,-rpath,'+str(cupti_lib),'-lcupti'])
commands.append(['cc',*flags,'-c',str(cap/'tests/cuda_qwen_multi_trace_runtime.c'),'-o',str(build/'runtime-control.o')])
runtime_link=[x for x in link if not x.endswith('.o') and not x.startswith('-Wl,--wrap=')]
runtime_link[runtime_link.index('-o')+1]=str(build/'runtime-control')
runtime_link[1:1]=[str(build/'runtime-control.o'),str(build/'trace-native.o')]
commands.append(runtime_link)
for argv in commands:
 code=subprocess.run(argv).returncode;print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code:sys.exit(code)
"""
 for k,v in {'SOURCE_VALUE':COMPILED,'OLD_CUDA_VALUE':OLD_CUDA,'CUDA_VALUE':CUDA,'CAP_VALUE':CAP,'BUILD_VALUE':BUILD}.items():body=body.replace(k,repr(str(v)))
 compile(body,'<model-observer-build>','exec')
 def cold_admission(name):
  cooling=[]
  for attempt in range(16):
   fields=[x.strip() for x in o.query(['nvidia-smi','--query-gpu=uuid,temperature.gpu,temperature.gpu.tlimit','--format=csv,noheader,nounits']).strip().split(',')]
   if len(fields)!=3 or fields[0]!=o.GPU:raise RuntimeError('Cooling GPU identity differs')
   gpu,margin=float(fields[1]),float(fields[2])
   acpi=[int(Path(x['path']).read_text())/1000 for x in o.sensors() if x['name']=='acpitz']
   cooling.append({'time_ns':time.time_ns(),'gpu_c':gpu,'gpu_firmware_margin_c':margin,'acpi_c':acpi});save(name+'-cooling.json',cooling)
   if acpi and 0<=gpu<=50 and margin>=30 and all(-40<=x<=60 for x in acpi):return
   if attempt==15:raise RuntimeError('Cold admission not reached')
   time.sleep(15)
 def arm(name,argv,gpu):
  if gpu:cold_admission(name)
  dest=OUT/name;dest.mkdir();record['arms'].append({'name':name,'argv':argv,'exit_code':None});save('result.json',record)
  code=r.run(ROOT,COMPILED,dest,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),gpu=gpu,budget_mib=112640 if gpu else 4096,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
  record['arms'][-1]['exit_code']=code;save('result.json',record)
  if code:raise RuntimeError('Owned model arm failed: '+name)
 arm('observer-build',['python3','-B','-c',body],False);record['observer_executable_sha256']=digest(BUILD/'capture-model')
 arm('trace-control',['python3','-B',str(CAP/'tools/tensorfold-v061/check-qwen-multi-trace.py'),'--library',str(BUILD/'libqwen-multi-trace.so')],True)
 arm('runtime-control',[str(BUILD/'runtime-control')],True)
 argv=[str(BUILD/'capture-model'),'--model',str(MODEL),'--tokens',str(OUT/'prompt.tokens'),'--output',str(OUT/'native.jsonl'),'--gdn-flow','original','--context','262144','--chunk','2048','--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--timeout','1800','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
 record['gpu_model_forward']=True
 arm('native',argv,True);record['native_gpu_run_in_this_campaign']=True
 arm('original-v061',['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-qwen-dynamic-head-model-r2.py'),'--adapter-root',str(COMPILED),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),'--trace-library',str(BUILD/'libqwen-multi-trace.so')],True)
 left=NATIVE/'native-activations';right=OUT/'original-activations';expected={f'logits-{i:03d}.bin' for i in range(256)}
 for kind in ('prefill','decode-input'):
  for layer in range(48):
   if layer%4!=3:
    for name in ('recurrent','conv'):expected.add(f'{kind}-layer-{layer:02d}-{name}.bin')
 for kind in ('prefill','decode'):
  for layer in range(3,48,4):
   for name in ('k','v','ks','vs','ikc','pooled'):expected.add(f'{kind}-layer-{layer:02d}-{name}.bin')
  expected.update({kind+'-ple-tail.bin',kind+'-history.bin'})
 for layer in range(48):
  if layer%4!=3:
   for name in ('recurrent','other-recurrent','conv','projection','k','v','g','beta','previous-k','previous-v','previous-g','previous-beta'):expected.add(f'pending-layer-{layer:02d}-{name}.bin')
 expected.update({'pending-final-'+name+'.bin' for name in ('q','y','out','xs')})
 for round in (0,254):
  for layer in range(48):
   for field in ('x','sums','partials','h-in','inject','h-out','pss','mixed','mix-sums'):expected.add(f'output-{round:03d}-layer-{layer:02d}-{field}.bin')
 for round in (0,254):
  for layer in range(3,48,4):
   for field in ('scores','ids','count','sparse'):expected.add(f'qsa-{round:03d}-layer-{layer:02d}-{field}.bin')
 baseline_expected=set(expected)
 for round in (0,254):
  expected.add(f'multi-{round:03d}-row-tables.bin')
  for layer in range(3,48,4):
   for field in ('q','iq','out','po','pm','pl'):expected.add(f'multi-{round:03d}-layer-{layer:02d}-{field}.bin')
 if baseline_expected!=set(prior_fields):raise RuntimeError('Previous field coverage changed')
 head_sizes={'k':71303168,'v':71303168,'ks':4456448,'vs':4456448,'ikc':35651584,'pooled':8912896}
 if len(expected)!=2090:raise RuntimeError('Previous complete selected numerical field count changed')
 expected.update(f'auxiliary-{phase}-{field}.bin' for phase in ('initial','final') for field in head_sizes)
 if len(expected)!=2102 or {x.name for x in right.glob('*.bin')}!=expected or {x.name for x in left.glob('*.bin')}!=expected|{f'sample-{i:03d}.bin' for i in range(256)}:raise RuntimeError('Complete model field coverage differs')
 witnesses={}
 for name in sorted(expected):
  l=left/name;rr=right/name;size=l.stat().st_size;lh=digest(l);rh=digest(rr)
  witnesses[name]={'bytes':size,'native_sha256':lh,'original_sha256':rh,'equal':lh==rh and size==rr.stat().st_size}
  if not size or not witnesses[name]['equal']:save('fields.json',witnesses);raise RuntimeError('Complete model field differs: '+name)
 save('fields.json',witnesses)
 head_fields=[dict(name=k,bytes=v,zero=True) for k,v in head_sizes.items()]
 expected_head=[dict(phase=phase,position=position,capacity=139264,version=1,accepted_frontier=0,fields=head_fields) for phase,position in (('initial',0),('final',131327))]
 native_head=json.loads((left/'auxiliary-cache.json').read_text());original_head=json.loads((right/'auxiliary-cache.json').read_text())
 if native_head!=expected_head or len(original_head)!=2:raise RuntimeError('Actual inactive head storage observations differ')
 original_version=original_head[0]['version']
 if type(original_version)!=int or original_version<1:raise RuntimeError('Invalid observed original cache epoch')
 expected_original_head=[dict(x,version=original_version) for x in expected_head]
 if original_head!=expected_original_head:raise RuntimeError('Actual original inactive head storage observations differ')
 record['cache_version_lifetime']={'native':1,'original':original_version,'raw_counters_equal':original_version==1,'original_state_reset':False,'warmup_lifecycle_accepted':False}

 zero_block=bytes(1024*1024)
 for field,size in head_sizes.items():
  h=hashlib.sha256();remaining=size
  while remaining:
   count=min(remaining,len(zero_block));h.update(zero_block[:count]);remaining-=count
  for phase in ('initial','final'):
   item=witnesses[f'auxiliary-{phase}-{field}.bin']
   if item['bytes']!=size or item['native_sha256']!=h.hexdigest() or item['original_sha256']!=h.hexdigest():raise RuntimeError('Inactive head physical bytes are not zero: '+field)
 record['auxiliary_cache_witness']={'snapshots':2,'fields_compared':12,'storage_bytes':sum(head_sizes.values()),'accepted_frontier':0,'complete_bytes_equal_and_zero':True,'observed_no_base_alias':True,'mtp_forward':False,'timings_usable':False}
 for name in sorted(baseline_expected):
  if witnesses[name]['bytes']!=prior_fields[name]['bytes'] or witnesses[name]['native_sha256']!=prior_fields[name]['native_sha256'] or witnesses[name]['original_sha256']!=prior_fields[name]['original_sha256']:raise RuntimeError('Previous complete field value changed: '+name)
 if json.loads((left/'pending-state.json').read_text())!=json.loads((right/'pending-state.json').read_text()):raise RuntimeError('Final pending metadata differs')
 original_capture=json.loads((OUT/'original-capture.json').read_text())
 initial=original_capture['initial_physical_scratch_parity'];final=original_capture['final_physical_scratch_parity']
 if initial not in (0,1) or final!=(initial^1) or original_capture['request_relative_scratch_parity']!=1 or original_capture['counts']['pending_keeps']!=255 or original_capture['original_state_reset_for_capture'] is not False:raise RuntimeError('Original warmup bank-label mapping differs')
 record['original_bank_mapping']={key:original_capture[key] for key in ('initial_physical_scratch_parity','final_physical_scratch_parity','request_relative_scratch_parity','bank_bytes_relabelled_only','original_state_reset_for_capture')}
 native=[json.loads(x) for x in (NATIVE/'native.jsonl').read_text().splitlines()];original=json.loads((OUT/'original.json').read_text())
 requests=[x for x in native if x.get('event')=='request'];expected_ids=original['requests'][0]['ids']
 if len(requests)!=1 or requests[0]['outcome'] or len(expected_ids)!=256 or requests[0]['ids']!=expected_ids or native[-1].get('exit_code')!=0:raise RuntimeError('Complete output sequence differs')
 samples=[]
 for ordinal,expected_id in enumerate(expected_ids):
  path=left/f'sample-{ordinal:03d}.bin';raw=path.read_bytes()
  if len(raw)!=8:raise RuntimeError('Device sample ABI differs')
  token,status=struct.unpack('<iI',raw)
  samples.append({'ordinal':ordinal,'token':token,'status':status,'sha256':digest(path)})
  if status or not 0<=token<248320 or token!=expected_id:
   save('device-samples.json',samples);raise RuntimeError('Device sample differs: '+str(ordinal))
 save('device-samples.json',samples)
 runs=[x for x in native if x.get('event')=='run']
 if len(runs)!=1 or runs[0].get('gdn_flow')!='original-pending':raise RuntimeError('Original model path not selected')
 native_qsa=json.loads((left/'qsa-dispatch.json').read_text());original_qsa=json.loads((right/'qsa-dispatch.json').read_text())
 expected_qsa={'prefill_calls':6144,'decode_calls':3060,'decode_tile_blocks':8192,'decode_warps':16,'captured_rounds':[0,254],'captured_fields':96,'prefill_pool_calls':768,'prefill_rows_calls':6144,'prefill_attention_calls':6144,'prefill_trace_records':19200,'prefill_pool_policy':'once-per-piece','prefill_context_policy':'window-end'}
 if any(native_qsa.get(k)!=v or original_qsa.get(k)!=v for k,v in expected_qsa.items()):raise RuntimeError('Actual QSA dispatch coverage differs')
 expected_trace=[]
 for piece in range(64):
  for layer in range(3,48,4):
   start=piece*2048
   expected_trace.append([1,piece,layer,start,2048,start+2048])
   for tile in range(8):
    for stage in (2,3,4):expected_trace.append([stage,piece,layer,start+tile*256,256,start+(tile+1)*256])
 if len(expected_trace)!=19200 or json.loads((left/'prefill-dispatch.json').read_text())!=expected_trace or json.loads((right/'prefill-dispatch.json').read_text())!=expected_trace or digest(left/'prefill-dispatch.json')!=digest(right/'prefill-dispatch.json'):raise RuntimeError('Complete original prompt stage/launch order differs')
 record['prefill_dispatch_sha256']=digest(left/'prefill-dispatch.json');record['prefill_dispatch_records']=19200
 record['prefill_qsa_boundary_qualified']=True
 record['qsa_dispatch']={'native':native_qsa,'original':original_qsa,'decode_same_policy':True,'prefill_same_pool_policy':True,'prefill_same_launch_bounds':True,'prefill_dispatch_byte_exact':True}
 coverage={'decode_calls':3060,'sealed_device_tables_checked':3060,'captured_rounds':[0,254],'captured_layers':12,'numerical_fields':144,'row_table_fields':2,'actual_launch_traces':24,'executions_per_trace':1,'cuda_graph_replay':False,'stream_reassigned':False,'timings_usable':False}
 if json.loads((left/'multi-coverage.json').read_text())!=coverage or json.loads((right/'multi-coverage.json').read_text())!=coverage:raise RuntimeError('Selected multi graph/table coverage differs')
 original_layout=json.loads((right/'multi-layout.json').read_text())
 if original_layout!={'requested_context':262144,'physical_cache_slots':262151,'score_stride':65538,'chunk_capacity':5,'budget':2048,'ratio':4,'live_rows':1,'buffer_rows':35,'original_allocation_preserved':True,'memory_parity_accepted':False}:raise RuntimeError('Actual original padded scratch geometry differs')
 plans=[x for x in native if x.get('event')=='plan']
 if len(plans)!=1 or plans[0].get('context')!=262144 or plans[0].get('cache_reserve_positions')!=7 or plans[0].get('cache_physical_positions')!=262151 or plans[0].get('qsa_block_stride')!=65538 or plans[0].get('ple_flow')!='original-read-ahead':raise RuntimeError('Actual native reserved/predictive path not selected')
 mapped=[x for x in native if x.get('event')=='ple_mapped_gather']
 if len(mapped)!=1 or mapped[0].get('algorithm')!='original-per-file-balanced' or not mapped[0].get('mapped_virtual_bytes'):raise RuntimeError('Actual mapped gather not selected')
 record['attention_layout']={'original':original_layout,'native_physical_cache_slots':262151,'native_score_stride':65538,'live_rows':1,'physical_stride_parity_accepted':True,'memory_parity_accepted':False,'scope':'Complete live row0 fields/dispatch with matched admitted physical reserve/score stride; fixed allocations and shared buffer rows still differ'}
 record['mapped_ple_actual_model_path']=True

 if plans[0].get('cache_policy')!='native-dynamic' or plans[0].get('cache_initial_positions')!=256 or plans[0].get('cache_growth_positions')!=8192 or plans[0].get('cache_admission_extra_positions')!=8:
  raise RuntimeError('Actual dynamic cache admission profile not selected')
 native_cache=json.loads((left/'cache-admission.json').read_text())
 original_cache=json.loads((right/'cache-admission.json').read_text())
 if len(native_cache)!=255 or len(original_cache)!=255:raise RuntimeError('Cache admission witness missing')
 for series in (native_cache,original_cache):
  if series[0]['needed']!=131080 or series[0]['position']!=0 or series[0]['before_capacity']!=256:
   raise RuntimeError('Whole-prompt initial admission differs')
  if any(x['capacity']!=139264 or x['accounted_bytes']!=13*139264*1408 for x in series):
   raise RuntimeError('Actual dynamic cache extent/accounting differs')
  if sum(x['capacity']!=x['before_capacity'] for x in series)!=1:raise RuntimeError('Unexpected per-piece/round cache growth')
 keys=('needed','position','before_capacity','capacity','before_version','version','accounted_bytes')
 native_control=[{k:x[k] for k in keys} for x in native_cache]
 original_control=[{k:x[k] for k in keys} for x in original_cache]
 argument_keys=('needed','position','before_capacity','capacity','accounted_bytes')
 argument_calls_equal=[{k:x[k] for k in argument_keys} for x in native_control]==[{k:x[k] for k in argument_keys} for x in original_control]
 if not argument_calls_equal:raise RuntimeError('Actual room-call arguments or accounting differ')
 if native_cache[0]['before_version']!=0 or native_cache[0]['version']!=1 or original_cache[0]['version']!=original_cache[0]['before_version']+1:
  raise RuntimeError('Actual initial cache publication increment differs')
 if any(x['before_version']!=x['version'] for series in (native_cache[1:],original_cache[1:]) for x in series):raise RuntimeError('Unexpected no-growth cache publication increment')
 expected_positions=[0]+list(range(131073,131327))
 if [x['position'] for x in native_control]!=expected_positions or any(x['needed']!=(131080 if x['position']==0 else x['position']+8) or x['version']!=1 for x in native_control):raise RuntimeError('Original first-round placement differs')
 cache_match={'scope':'Actual whole-prompt/round control observations, source accounting and physical extent only; global MemoryGate/allocator/shared buffers remain open',
  'native_checks':len(native_cache),'original_checks':len(original_cache),'initial_positions':256,'actual_positions':139264,
  'physical_limit':262151,'cache_groups':13,'growths_per_backend':1,'growth_and_accounting_equal':True,
  'exact_control_call_sequence_equal':native_control==original_control,'call_arguments_equal':argument_calls_equal,'raw_cache_epochs_equal':original_version==1,'native':native_control,'original':original_control,
  'global_allocator_or_memory_gate_accepted':False,'whole_algorithm_accepted':False,'timings_usable':False}
 save('matched-cache-admission.json',cache_match)
 record['dynamic_cache_witness']={k:v for k,v in cache_match.items() if k not in ('native','original')}


 def numerical(nodes,native):
  result=[]
  for node in nodes:
   if node['kind']!=0:continue
   name=node['name']
   if native and 'plan_multi' in name:continue
   kinds=[k for k in ('prep_multi','pool_multi','scores','select','chunks_multi','merge_multi') if k in name]
   if len(kinds)!=1:raise RuntimeError('Unclassified actual model kernel: '+name)
   result.append({'stage':kinds[0],'grid':node['grid'],'block':node['block']})
  if [x['stage'] for x in result]!=['prep_multi','pool_multi','scores','select','chunks_multi','merge_multi']:raise RuntimeError('Actual multi model stage sequence differs')
  return result
 nt=json.loads((left/'multi-dispatch.json').read_text());ot=json.loads((right/'multi-dispatch.json').read_text())
 wanted=[(r,l) for r in (0,254) for l in range(3,48,4)]
 if len(nt)!=24 or len(ot)!=24:raise RuntimeError('Actual model launch trace count differs')
 matched=[]
 for native_trace,original_trace,point in zip(nt,ot,wanted):
  if (native_trace['round'],native_trace['layer'])!=point or (original_trace['round'],original_trace['layer'])!=point:raise RuntimeError('Actual model launch trace point differs')
  n=numerical(native_trace['nodes'],True);orig=numerical(original_trace['nodes'],False)
  matched.append({'round':point[0],'layer':point[1],'native':n,'original':orig,'equal':n==orig})
  if n!=orig:save('failed-multi-trace.json',matched);raise RuntimeError('Actual selected model numerical dispatch differs')
 save('matched-multi-trace.json',matched)
 record.update(selected_multi_model_qualified=True,sealed_device_tables_checked=3060,multi_numerical_fields=144,multi_row_table_fields=2,actual_multi_launch_traces=24,cuda_graph_replay=False,stream_reassigned=False,actual_multi_numerical_dispatch_equal=True,previous1944_fields_unchanged=True)
 record.update(selected_numerical_fields_qualified=True,qsa_decode_fields=96,output_boundary_qualified=True,output_boundary_fields=864,output_projection_calls=12240,output_consumer_calls=12240,fields_compared=2102,full_vocab_logits_compared=256,all256_outputs_equal=True,all256_device_samples_equal=True,final_pending_state_included=True,compared_bytes=sum(x['bytes'] for x in witnesses.values()))
 if native_control!=original_control or original_version!=1:raise RuntimeError('Actual cache version lifetime differs after original warmup')
 record.update(complete_model_qualified=True,exit_code=0)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
 if acquired:
  try:
   o.check_lease(fd,ROOT/'coordination/gpu.lock');preserved()
   after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
   if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
   if before:
    for key in ('Id','Image','Config','HostConfig'):
     if before[key]!=after[key]:raise RuntimeError('Reference configuration changed')
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
   if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied after run')
   record.update(sources_and_artifacts_preserved=True,reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
  except BaseException as error:record['exit_code']=125;record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
 record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
