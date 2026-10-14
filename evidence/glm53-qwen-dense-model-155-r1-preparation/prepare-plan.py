# SPDX-License-Identifier: MIT
# Retained executed evidence command; frozen destinations intentionally refuse overwrite.
import datetime,fcntl,hashlib,json,os,re,struct,subprocess
from pathlib import Path
r=Path.cwd();H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((r/'config/glm53-qwen-routed-model-155-r1-plan.json').read_text())
d=r/'evidence/glm53-qwen-dense-model-155-r1-preparation';d.mkdir()
p=dict(old);p['source']={f:H(r/f) for f in old['source']}
p.update(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),run_id='glm53-qwen-dense-model-155-r1',checkpoint=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),working_candidate='C17 GLM prefill uses original Qwen dense Q8 F16/I8 WMMA shape dispatch including K128; compact experts and decode unchanged',previous_run_id='glm53-qwen-dense-functional-155-r1')
p['command']=list(old['command']);oi=p['command'].index('--output')+1;p['command'][oi]='evidence/'+p['run_id']+'/bench.jsonl'
p['executable_sha256']=H(r/p['command'][0])
p['environment']=dict(old['environment']);p['environment']['ROCPROF_OUTPUT_PATH']=str(r/'evidence'/p['run_id'])
p['environment']['ROCPROF_OUTPUT_FILE_NAME']='glm53-qwen-dense-trace'
p['runtime_trace']=dict(old['runtime_trace'])|{'numerical_source_changed':True,'decode_dispatch_composition_changed':False,'prepared_routed_MMQ_column_grid_changed':False,'expert_prefill':'compact','executable_changed':True,'repeated_control_for_new_runtime_trace_only':False,'dense_prefill':'wmma','retained_original_trace_reference':'evidence/glm53-qwen-routed-model-155-r1','retained_unprofiled_reference':'evidence/glm53-optimized-model-functional-155-r1'}
p['scope']='New dense Q8 F16/I8 WMMA graph only on original Flash model, identical physical2048/chunk2048/context4096/C1/greedy/TG128 and installed trace settings. All8 new dense operator cases pass; original compact expert numerical limitations remain. Report all output drift; this is not independent model quality or .157 performance qualification. No old model rerun, token padding, benchmark change or other host.'
p['preparation_directory']=str(d.relative_to(r))
p['source']['tests/glm53_decode_index_gpu.inc']=H(r/'tests/glm53_decode_index_gpu.inc')
for f in ['config/glm53-mmq-grid-functional-qualification.json','evidence/glm53-mmq-grid-r1-preparation/notifications.json','evidence/glm53-mmq-grid-r1-preparation/artifacts-after.json']:
 p['source'][f]=H(r/f)
assert H(r/'run/glm53-qwen-routed-r1/candidate/synapse-lie-bench')=='b6182d1aff5f76edcada0c5fefce1d3cd7eef64e6ae37ede58239ba60381c0d8'
functional=json.loads((r/'config/glm53-qwen-dense-functional-155-r1-plan.json').read_text())
p['host_checks']=functional['host_checks']+['evidence/glm53-qwen-dense-r1-preparation/analyzer-tests.json']
for name in functional['source']:p['source'][name]=H(r/name)
for name in ['config/glm53-qwen-dense-functional-qualification.json','evidence/glm53-qwen-dense-r1-preparation/notifications.json','evidence/glm53-qwen-dense-r1-preparation/analyzer-tests.json','tools/analyze-glm53-runtime-trace.py','tests/glm53_runtime_trace_test.py']:
 p['source'][name]=H(r/name)
for name in p['host_checks']:assert json.loads((r/name).read_text())['exit_code']==0
p['numerical_limitations']=dict(old['numerical_limitations'])|{'new_dense_cases_passed':8,'new_dense_independent_packing_differences':0,'new_dense_FP64_dots':30672,'new_dense_FP64_threshold_exceedances':0,'prior_compact_expert_failures_retained':True,'all_synthetic_numerical_tests_pass':False}
import shutil
dest=r/'run/glm53-qwen-dense-r1/candidate';dest.mkdir(parents=True,exist_ok=False)
for name in ['synapse-lie-bench','test_glm53_numeric_gpu']:
 shutil.copy2(r/'.deps/glm53-mmq-candidate'/name,dest/name)
artifacts={name:H(dest/name) for name in ['synapse-lie-bench','test_glm53_numeric_gpu']}
with (d/'artifacts.json').open('x') as f:json.dump({'candidate':artifacts,'reference_bench_sha256':old['executable_sha256'],'reference_recompiled_or_replayed':False,'existing_build_directory_reused':True},f,indent=2);f.write('\n')
p['source'][str((d/'artifacts.json').relative_to(r))]=H(d/'artifacts.json')
assert H(r/p['owner_authorization_path'])==p['owner_authorization_sha256']
assert json.loads((r/p['owner_authorization_path']).read_text())['peer_confirmation_required'] is False
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
lines=Path('/proc/net/fib_trie').read_text().splitlines()
ips=sorted({re.search(r'(\d+\.\d+\.\d+\.\d+)',lines[i-1]).group(1) for i,l in enumerate(lines) if '/32 host LOCAL' in l})
assert p['host'] in ips
fs=subprocess.run(['findmnt','-n','-o','UUID','--target',p['epoch']],capture_output=True,text=True)
assert fs.returncode==0 and fs.stdout.strip()==p['filesystem_UUID']
assert not os.listdir('/sys/class/kfd/kfd/proc')
temps=[int(t.read_text())/1000 for h in Path('/sys/class/hwmon').glob('hwmon*') if (h/'name').read_text().strip()=='k10temp' for t in h.glob('temp*_input')]
assert temps and max(temps)<=p['cpu_limit_celsius']
mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
assert mem>=p['minimum_available_memory_bytes']
epoch=Path(p['epoch']);reg=epoch/'runs.jsonl'
last=json.loads(reg.read_text().splitlines()[-1]);assert last['event']=='release' and last['run_id']==p['previous_run_id']
p['previous_registry_sha256']=H(reg)
def ident(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split();return dict(pid=pid,start=int(s[19]),group=int(s[2]))
 except FileNotFoundError:return None
prior=r/'evidence'/p['previous_run_id']
strong=json.loads((prior/'strong-closure.json').read_text());assert strong['original_lease_free'] and strong['artifacts_verified']
supervisor=json.loads((prior/'admission.json').read_text())['supervisor'];child=json.loads((prior/'child.json').read_text())
for i in [supervisor,child]:
 live=ident(i['pid']);assert live is None or live['start']!=i['start']
assert not [i for a in Path('/proc').iterdir() if a.name.isdecimal() if (i:=ident(int(a.name))) and i['group']==child['group']]
fd=os.open(epoch/'gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(fd);assert {'device':s.st_dev,'inode':s.st_ino}==p['lease'];fcntl.flock(fd,fcntl.LOCK_UN)
finally:os.close(fd)
for name,expected in p['models'].items():
 s=os.stat(name);assert {f:getattr(s,f) for f in expected}==expected,name
ids=json.loads((r/'evidence/glm53-existing-bench-input-2048-r1/physical-ids.json').read_text());assert len(ids)==2048
assert hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()==p['contract']['physical_ids_LE_sha256']
for f,h in old['source'].items():
 if f.startswith('.deps/glm53-lie-bench-core/') or f.startswith('.deps/glm53-qwen-'):assert H(r/f)==h,f
v={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'local_IPs':ips,'boot':p['boot'],'filesystem_UUID':p['filesystem_UUID'],'global_KFD':[],'CPU_celsius':temps,'MemAvailable_bytes':mem,'original_lease_free':True,'prior_supervisor_child_group_retired':True,'registry_sha256':H(reg),'source_files_verified':len(p['source']),'original_model_six_stat_fields_unchanged':True,'physical_prompt_tokens':len(ids),'physical_ids_LE_sha256':p['contract']['physical_ids_LE_sha256'],'frozen_benchmark_core_and_selected_Qwen_kernels_unchanged':True,'actual_exit_code':0,'GPU_started':False,'peer_confirmation_required':False}
with (d/'global-preflight.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
p['source'][str((d/'global-preflight.json').relative_to(r))]=H(d/'global-preflight.json')
pp=r/'config/glm53-qwen-dense-model-155-r1-plan.json'
with pp.open('x') as f:json.dump(p,f,indent=2);f.write('\n')
import tarfile
with tarfile.open(d/'candidate-source.tar.gz','w:gz') as archive:
 for f,h in p['source'].items():
  source=r/f
  if not Path(f).is_absolute():
   assert H(source)==h
   archive.add(source,arcname=f,recursive=False)
print(json.dumps({'plan':str(pp.relative_to(r)),'sha256':H(pp),'source_files':len(p['source']),'executable_sha256':p['executable_sha256'],'preflight':v}))
