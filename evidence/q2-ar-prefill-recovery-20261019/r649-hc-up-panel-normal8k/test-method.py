# SPDX-License-Identifier: MIT
"""CPU scope/protocol/readers, preserving the exercised owned keeper flow."""
import ast,copy,csv,hashlib,importlib.util,io,json,tempfile,tarfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=module('new_keeper',H/'window-runner.py');p=read(H/'method-draft.json')
controls=[];stage_controls=[];trace_controls=[];prep_controls=[]
with tempfile.TemporaryDirectory()as tmp:
 root=Path(tmp);absent=root/'absent';m.validate_scope(p,absent,method_only=True)
 def refuse(label,q):
  try:m.validate_scope(q,absent,method_only=True)
  except Exception:controls.append(label)
  else:raise AssertionError('Invalid scope accepted: '+label)
 for key in ['label','schema','hypothesis','isolation','cpu_limit_mc','whole_seconds','context','tg','chunk','same_binary','same_executable_path','normal_default_changed','model_path','normal_cache','lease_policy','leases','ports','quality_assessed','profile_depths','variant_environment_by_arm','expected_event_counts','loaded_image_scope_by_arm','loaded_image_sources_by_arm','expected_identity','expected_build_info','native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_hc_dispatch_counts','expected_hc_inventory','expected_image']:
  q=copy.deepcopy(p);v=q[key];q[key]=not v if type(v)is bool else v+1 if type(v)is int else v+'bad'if type(v)is str else []if type(v)is dict else {'bad':1}
  refuse(key,q)
 for key in ('local_inputs','staged_sha256','staged_sizes'):
  for name in ('qwen-control','qwen-candidate','review.py','expected-native-deferred.hsaco','expected-native-view.hsaco','expected-panel-deferred.hsaco','expected-panel-view.hsaco','expected-pack.hsaco','hc-inventory.py','expected-hc-inventory.json'):
   q=copy.deepcopy(p);del q[key][name];refuse(key+'-missing-'+name,q)
 for role in ('native-deferred','native-view','panel-deferred','panel-view','pack'):
  q=copy.deepcopy(p);q['staged_sha256']['expected-'+role+'.hsaco']='0'*64;refuse('different-'+role+'-image',q)
 q=copy.deepcopy(p);q['staged_sha256']['qwen-control']='0'*64;refuse('different-binary',q)
 q=copy.deepcopy(p);q['method_only_draft']=False;refuse('draft-admission',q)
 oldsource=(E/'r646-hc-up-panel-model8k/window-runner.py').read_text();newsource=(H/'window-runner.py').read_text()
 assert newsource.count("str(root / name), '--suite'")==1
 normalizedsource=newsource.replace("str(root / name), '--suite'","str(root / 'qwen-bench'), '--suite'")
 old={x.name:x for x in ast.parse(oldsource).body if isinstance(x,ast.FunctionDef)};new={x.name:x for x in ast.parse(normalizedsource).body if isinstance(x,ast.FunctionDef)}
 preserved=[]
 for name in old.keys()-{'validate_scope','expected_specs','stage_bundle'}:
  assert ast.dump(old[name],include_attributes=False)==ast.dump(new[name],include_attributes=False),name;preserved.append(name)
 a=copy.deepcopy(old['stage_bundle']);b=new['stage_bundle']
 x=next(x for x in a.body if isinstance(x,ast.If));y=next(x for x in b.body if isinstance(x,ast.If))
 assert ast.literal_eval(y.test.comparators[0])==set(p['local_inputs'])
 x.test.comparators[0]=y.test.comparators[0];assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
 original_stdin=m.sys.stdin
 try:
  for kind in ('valid','missing','traversal','bad-size','symlink','hash','duplicate'):
   buffer=io.BytesIO();payload=b'private-stage-fixture\n'
   with tarfile.open(fileobj=buffer,mode='w')as tar:
    for name in p['local_inputs']:
     if kind=='missing'and name=='tokens.json':continue
     info=tarfile.TarInfo('../escape'if kind=='traversal'and name=='tokens.json'else name)
     data=payload+b'bad'if kind=='bad-size'and name=='tokens.json'else payload
     if kind=='symlink'and name=='tokens.json':info.type=tarfile.SYMTYPE;info.linkname='outside';tar.addfile(info);continue
     if kind=='hash'and name=='tokens.json':data=b'X'*len(payload)
     info.size=len(data);tar.addfile(info,io.BytesIO(data))
     if kind=='duplicate'and name=='tokens.json':tar.addfile(info,io.BytesIO(data))
   dest=root/('stage-'+kind);dest.mkdir();m.sys.stdin=types.SimpleNamespace(buffer=io.BytesIO(buffer.getvalue()))
   q=dict(staged_sha256={k:hashlib.sha256(payload).hexdigest()for k in p['local_inputs']},staged_sizes={k:len(payload)for k in p['local_inputs']})
   try:m.stage_bundle(dest,q)
   except Exception:assert kind!='valid';stage_controls.append(kind)
   else:assert kind=='valid'and all(x.read_bytes()==payload for x in dest.iterdir())
 finally:m.sys.stdin=original_stdin
 review=module('new_review',H/'review.py');core=module('new_core',H/'core-case.py')
 assert m.expected_specs()==review.expected_specs()==p['case_specs']
 for i,s in enumerate(p['case_specs']):
  argv,env=core.case_arguments(absent,i,p)
  assert str(absent/s['binary'])in argv and 'LIE_DIAG_HC_UP_PANEL'not in env
  assert core.command_record(absent,i,p)['same_binary']is False
  assert '--mtp'not in argv and argv[argv.index('--prefill-chunk')+1]=='2048'
  assert argv[argv.index('--gen-tokens')+1]==str(s['tg'])
  assert core.command_record(absent,i,p)['env_delta']==review.environment(i,p,absent)
 # Exact unchanged walk reader over completed 8K data, not a model re-run.
 oldh=E/'r635-q2-code-global32-model8k';prior=read(oldh/'window-plan.json');rawroot=oldh/prior['label']
 saved=read(rawroot/'independent-review.json');expected=saved['runs'][0]['points']
 assert review.W.walk(rawroot,'2-control-warmup',prior,[x['native_output_ids']for x in expected])==expected
 # The new metadata/ready gate independently refuses missing/fallback/wrong arm.
 stage=root/'prep';stage.mkdir();stem='1-profile-candidate-8192';spec=p['case_specs'][1]
 (stage/'expected-hc-inventory.json').write_text(json.dumps(p['expected_hc_inventory']))
 (stage/(stem+'-hc-inventory.json')).write_text(json.dumps(p['expected_hc_inventory']))
 ready=dict(state='ready',consumer='panel',slots=96,pack_calls=96,mirror_bytes=629145600,
  preparation_time_valid=True,preparation_ns=1,future_session_bytes=1,deferred_scratch_bytes=0,reserve_bytes=1,observed_available_bytes=1)
 for kind in ('valid','missing','fallback','arm','slots','packs','bytes','time'):
  q=copy.deepcopy(ready)
  if kind=='fallback':q['state']='native'
  if kind=='arm':q['consumer']='native'
  if kind=='slots':q['slots']=95
  if kind=='packs':q['pack_calls']=95
  if kind=='bytes':q['mirror_bytes']-=1
  if kind=='time':q['preparation_time_valid']=False
  (stage/(stem+'.log')).write_text(''if kind=='missing'else'LIE_HC_UP_PANEL_MODEL '+json.dumps(q)+'\n')
  try:review.hc_preparation(stage,stem,spec,p)
  except Exception:assert kind!='valid';prep_controls.append(kind)
  else:assert kind=='valid'
 control_stem='0-profile-control-8192'
 (stage/(control_stem+'-hc-inventory.json')).write_text(json.dumps(p['expected_hc_inventory']))
 (stage/(control_stem+'.log')).write_text('')
 assert review.hc_preparation(stage,control_stem,p['case_specs'][0],p)['model_preparation']is None
 (stage/(control_stem+'.log')).write_text('LIE_HC_UP_PANEL_MODEL '+json.dumps(ready)+'\n')
 try:review.hc_preparation(stage,control_stem,p['case_specs'][0],p)
 except Exception:prep_controls.append('native-control-cannot-prepare-mirrors')
 else:raise AssertionError('Native control unexpectedly prepares HC mirrors')
 # Build a clearly SYNTHETIC protocol fixture from real retained native trace
 # rows. Artificial pack rows/renamed candidate names are reader controls only.
 hist=E/'r646-hc-up-panel-model8k';hp=read(hist/'window-plan.json');hr=hist/hp['label'];hreview=read(hr/'independent-review.json')
 trace=hr/hreview['profiles'][0]['path']
 with trace.open()as f:reader=csv.DictReader(f);fields=reader.fieldnames;allrows=list(reader)
 selected=[];chunk=0;decode=False
 for row in sorted(allrows,key=lambda x:int(x['Start_Timestamp'])):
  if '::EmbedKernel('in row['Kernel_Name']:
   if int(row['Grid_Size_X'])//256==2048:chunk+=1
   else:decode=True
  if (0<chunk<=4 and not decode)or decode:selected.append(row.copy())
 first=min(int(x['Start_Timestamp'])for x in selected)
 artificial=[]
 for i in range(96):
  row=selected[0].copy();row.update(Kernel_Name=p['pack_kernel'],Dispatch_Id=str(-1000+i),Start_Timestamp=str(first-100000+i*100),End_Timestamp=str(first-100000+i*100+50))
  for k,v in zip(('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z'),(256,1,1,409600,1,1)):row[k]=str(v)
  artificial.append(row)
 fixture=root/'trace.csv'
 def write(rows):
  with fixture.open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 write(selected);control=review.P.trace_check(fixture,False,p,8192)
 renamed=copy.deepcopy(selected)
 for row in renamed:
  for role,name in p['native_hc_kernels'].items():
   if row['Kernel_Name']==name:row['Kernel_Name']=p['candidate_hc_kernels'][role]
 write(artificial+renamed);candidate=review.P.trace_check(fixture,True,p,8192)
 assert control['target_calls']==candidate['target_calls']==376
 assert review.P.compare_profiles(control,candidate)['closure_residual_ns']==0
 for kind in ('pack-count','pack-in-forward','missing-target','wrong-selection','partial-selection','geometry','duplicate','decode'):
  rows=copy.deepcopy(artificial+renamed)
  targets=[i for i,r in enumerate(rows)if r['Kernel_Name']in p['candidate_hc_kernels'].values()]
  i=targets[0]
  if kind=='pack-count':rows.pop(0)
  if kind=='pack-in-forward':rows[0]['Start_Timestamp']=rows[i]['Start_Timestamp'];rows[0]['End_Timestamp']=str(int(rows[i]['Start_Timestamp'])+1)
  if kind=='missing-target':rows.pop(i)
  if kind=='wrong-selection':rows[i]['Kernel_Name']=p['native_hc_kernels']['deferred']
  if kind=='partial-selection':
   for row in rows:
    if row['Kernel_Name']==p['candidate_hc_kernels']['view']:row['Kernel_Name']=p['native_hc_kernels']['view']
  if kind=='geometry':rows[i]['Grid_Size_Y']='39'
  if kind=='duplicate':rows.append(copy.deepcopy(rows[i]))
  if kind=='decode':rows[-1]['Kernel_Name']=p['candidate_hc_kernels']['view']
  write(rows)
  try:review.P.trace_check(fixture,True,p,8192)
  except Exception:trace_controls.append(kind)
  else:raise AssertionError('Trace defect accepted: '+kind)
 # The same oracle must reject the real old trace as evidence of new packs.
 try:review.P.trace_check(trace,False,p,8192)
 except Exception:trace_controls.append('old-model-trace-is-not-new-GPU-proof')
 else:raise AssertionError('Historical trace accepted as new model proof')
assert len(controls)>=55 and len(stage_controls)==6 and len(trace_controls)==9 and len(prep_controls)==8
source=['window-runner.py','core-case.py','review.py','profile-review.py','walk-review.py','storage-inspect.py','window_progress.py','launch-window.py','drive-window.py','external-check.py','hc-inventory.py','test-method.py']
result=dict(passed=True,CPU_only=True,GPU_used=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=controls,
 stage_negative_controls=stage_controls,trace_negative_controls=trace_controls,preparation_negative_controls=prep_controls,
 unchanged_owned_helpers=sorted(preserved),owned_helpers_and_main_flow_preserved=True,
 stage_extraction_body_unchanged_except_inventory=True,retained_actual_8K_walk_reader_passed=True,two_normal_binaries_and_no_HC_override=True,native_zero_packs_candidate96=True,
 synthetic_trace_fixture_not_GPU_qualification=True,synthetic_target_calls=376,
 source_sha256={n:sha(H/n)for n in source})
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,scope_refusals=len(controls),stage_refusals=len(stage_controls),trace_refusals=len(trace_controls),preparation_refusals=len(prep_controls),GPU_used=False)))
