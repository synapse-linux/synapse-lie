# SPDX-License-Identifier: MIT
"""Actual 128K model with original prompt pool/window dispatch and all previous complete numerical witnesses."""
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
if a.attempt != 'native-qsa-pool-model-r1' or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):p.error('Expected private model attempt/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
SDK=ROOT/'evidence/native-qsa-pool-window-r1';COMPILED=ROOT/'builds/native-qsa-pool-window-r1/source'
OLD_CUDA=ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'
CUDA=ROOT/'builds/native-qsa-pool-window-r1/cuda';OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
PRIOR=ROOT/'evidence/tensorfold-ar-controls-r1'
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
 'algorithmic_parity_accepted':False,'output_boundary_qualified':False,'performance_accepted':False,'production_model_selection':False,'gpu_model_forward':False,'timings_usable':False}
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
 for path,expected in [
  (SDK/'result.json','3c59e93e908f250f54b54fc6ddeebae71088916129f58e0344bfe3a818b2ca4e'),
  (ROOT/'evidence/native-qsa-selector-model-r1/result.json','7fac6f8169e4d4db89e6674987c89336a48fe9c6109ae93ca2c8a11781ac2d10')]:
  if digest(path)!=expected:raise RuntimeError('Retained qualification receipt changed')
  previous=json.loads(path.read_text());retired(previous)
  if previous['exit_code']:raise RuntimeError('Required predecessor qualification missing')
  artifacts[str(path)]=expected
  artifacts.update(previous['retained_artifacts_sha256'])
  if path.parent==SDK:
   if len(previous['arms'])!=17 or any(x['exit_code'] for x in previous['arms']) or previous['production_changes']!=['include/lie/cuda_qsa_score.h','kernels/cuda/qsa_score.cu','src/cuda_attn_block.c','src/cuda_qsa_score_contract.c'] or previous['production_additions'] or previous['focused_arm64_tests_per_configuration']!=2 or not previous['operator_qualified'] or previous['qsa_complete_cases']!=40 or previous['attention_complete_cases']!=36:raise RuntimeError('Original pool/window SDK and operator gate differs')
   artifacts.update({str(CUDA/name):h for name,h in previous['candidate_artifacts_sha256'].items()})
   record['compiled_source_manifest_sha256']=digest(COMPILED/'source-manifest.json')
   if record['compiled_source_manifest_sha256']!=previous['compiled_source_manifest_sha256'] or record['compiled_source_manifest_sha256']!='cebe069629570b990623f311c4910b3ba6e88a056ec5d3e82dee56efd5e4b2ef':raise RuntimeError('Candidate source binding differs')
   record['sdk_postflight_sha256']=expected
  else:
   if previous['complete_model_qualified'] is not True or previous['fields_compared']!=1944 or previous['output_boundary_qualified'] is not True:raise RuntimeError('Previous complete model gate differs')
   record['previous_model_result_sha256']=expected
  sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
 record['arm64_fixture_gate']='Integrated SDK has two Release and two ASan/UBSan/LSan contracts; full model diagnostic is separately compiled with sanitizers'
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
 for kind in ('native','original'):(OUT/(kind+'-activations')).mkdir()
 mounts=[(str(x),str(x),False) for x in sources]+[(str(CUDA),str(CUDA),False),(str(OLD_CUDA),str(OLD_CUDA),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False)]
 mounts += [(str(x),str(x),True) for x in (BUILD,OUT,CACHE)]
 env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2','LIE_STATE_LOGITS_CAPTURE_DIR':str(OUT/'native-activations'),'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
 body=r"""import json,shlex,subprocess,sys
from pathlib import Path
source=Path(SOURCE_VALUE);cuda=Path(CUDA_VALUE);old_cuda=Path(OLD_CUDA_VALUE);cap=Path(CAP_VALUE);build=Path(BUILD_VALUE)
flags=['-std=c17','-O1','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror','-fsanitize=address,undefined','-fno-omit-frame-pointer','-D_POSIX_C_SOURCE=200809L','-I'+str(source/'include'),'-I'+str(source/'src'),'-I/usr/local/cuda/include']
commands=[['cc',*flags,'-c',str(source/'tools/cuda-bench.c'),'-o',str(build/'bench.o')],['cc',*flags,'-c',str(cap/'tests/cuda_qsa_pool_model_capture.c'),'-o',str(build/'capture.o')]]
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
link.extend(['-fsanitize=address,undefined',*['-Wl,--wrap='+name for name in ('lie_cuda_qwen_state_resolve','lie_cuda_qwen_state_poll','lie_cuda_linear_cycle_enqueue','lie_cuda_sampling_enqueue','lie_cuda_qmm_partials_guard_enqueue','lie_cuda_hc_prompt_block_guard_enqueue','lie_cuda_qsa_select_guarded_enqueue','lie_cuda_qsa_pool_guarded_enqueue','lie_cuda_qsa_rows_guarded_enqueue','lie_cuda_attention_enqueue')]])
commands.append(link)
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
 argv=[str(BUILD/'capture-model'),'--model',str(MODEL),'--tokens',str(OUT/'prompt.tokens'),'--output',str(OUT/'native.jsonl'),'--gdn-flow','original','--context','262144','--chunk','2048','--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','64','--memory-budget-mib','112640','--timeout','1800','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--sampling','device']
 record['gpu_model_forward']=True;arm('native',argv,True)
 arm('original-v061',['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-qsa-pool-model.py'),'--adapter-root',str(COMPILED),'--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT)],True)
 left=OUT/'native-activations';right=OUT/'original-activations';expected={f'logits-{i:03d}.bin' for i in range(256)}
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
 if len(expected)!=1944 or {x.name for x in right.glob('*.bin')}!=expected or {x.name for x in left.glob('*.bin')}!=expected|{f'sample-{i:03d}.bin' for i in range(256)}:raise RuntimeError('Complete model field coverage differs')
 witnesses={}
 for name in sorted(expected):
  l=left/name;rr=right/name;size=l.stat().st_size;lh=digest(l);rh=digest(rr)
  witnesses[name]={'bytes':size,'native_sha256':lh,'original_sha256':rh,'equal':lh==rh and size==rr.stat().st_size}
  if not size or not witnesses[name]['equal']:save('fields.json',witnesses);raise RuntimeError('Complete model field differs: '+name)
 save('fields.json',witnesses)
 if json.loads((left/'pending-state.json').read_text())!=json.loads((right/'pending-state.json').read_text()):raise RuntimeError('Final pending metadata differs')
 original_capture=json.loads((OUT/'original-capture.json').read_text())
 initial=original_capture['initial_physical_scratch_parity'];final=original_capture['final_physical_scratch_parity']
 if initial not in (0,1) or final!=(initial^1) or original_capture['request_relative_scratch_parity']!=1 or original_capture['counts']['pending_keeps']!=255 or original_capture['original_state_reset_for_capture'] is not False:raise RuntimeError('Original warmup bank-label mapping differs')
 record['original_bank_mapping']={key:original_capture[key] for key in ('initial_physical_scratch_parity','final_physical_scratch_parity','request_relative_scratch_parity','bank_bytes_relabelled_only','original_state_reset_for_capture')}
 native=[json.loads(x) for x in (OUT/'native.jsonl').read_text().splitlines()];original=json.loads((OUT/'original.json').read_text())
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
 record.update(complete_model_qualified=True,qsa_decode_fields=96,output_boundary_qualified=True,output_boundary_fields=864,output_projection_calls=12240,output_consumer_calls=12240,fields_compared=1944,full_vocab_logits_compared=256,all256_outputs_equal=True,all256_device_samples_equal=True,final_pending_state_included=True,compared_bytes=sum(x['bytes'] for x in witnesses.values()),exit_code=0)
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
