# SPDX-License-Identifier: MIT
"""Exercise exact scope, original walk/trace readers and retained keeper flow."""
import ast,copy,hashlib,importlib.util,json,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mod(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=mod('new_keeper',H/'window-runner.py');p=read(H/'method-draft.json')
with tempfile.TemporaryDirectory()as d:
 absent=Path(d)/'absent';m.validate_scope(p,absent,method_only=True)
 controls=[]
 def refuse(label,q):
  try:m.validate_scope(q,absent,method_only=True)
  except Exception:controls.append(label)
  else:raise AssertionError('Invalid scope accepted: '+label)
 for k in ['label','schema','hypothesis','isolation','cpu_limit_mc','whole_seconds','context','tg','chunk','same_binary','same_executable_path','normal_default_changed','model_path','normal_cache','lease_policy','leases','ports','quality_assessed','profile_depths','variant_environment_by_arm','expected_event_counts','loaded_image_scope_by_arm','loaded_image_sources_by_arm','expected_identity','expected_build_info','native_attention_kernel','candidate_attention_kernel','native_dense_kernel','native_early_kernel','expected_image','depths','walk_ctx_max','expected_rows_by_point','expected_attention_dispatch_counts','prior_component_qualification','candidate_early_kernel','variant_environment_variable']:
  q=copy.deepcopy(p);v=q[k]
  q[k]=not v if type(v)is bool else v+1 if type(v)is int else v+'bad'if type(v)is str else []if type(v)is dict else {'bad':1}
  refuse(k,q)
 for key in ['local_inputs','staged_sha256','staged_sizes']:
  for n in ['qwen-control','qwen-candidate','review.py','expected-parent.hsaco','expected-candidate.hsaco']:
   q=copy.deepcopy(p);del q[key][n];refuse(key+'-missing-'+n,q)
 q=copy.deepcopy(p);q['staged_sha256']['qwen-control']='0'*64;refuse('different-model-binary',q)
 for role in ['parent','candidate']:
  q=copy.deepcopy(p);q['staged_sha256']['expected-'+role+'.hsaco']='0'*64;refuse('different-'+role+'-image',q)
 q=copy.deepcopy(p);q['method_only_draft']=False;refuse('draft-admission',q)
 old=ast.parse((E/'r636-q2-code-global32-model256k/window-runner.py').read_text());new=ast.parse((H/'window-runner.py').read_text());a={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)};b={n.name:n for n in new.body if isinstance(n,ast.FunctionDef)}
 preserved=[]
 for name in sorted(set(a)-{'validate_scope','expected_specs','main','stage_bundle'}):
  assert ast.dump(a[name],include_attributes=False)==ast.dump(b[name],include_attributes=False),name;preserved.append(name)
 # Stage extraction preserves all body logic; only the independently pinned
 # inventory set changes from two binaries to one.
 oldstage=copy.deepcopy(a['stage_bundle']);newstage=copy.deepcopy(b['stage_bundle'])
 def inventory_literal(node):
  statement=next(n for n in node.body if isinstance(n,ast.If))
  return statement.test.comparators[0]
 x=inventory_literal(oldstage);y=inventory_literal(newstage)
 assert ast.literal_eval(y)==set(p['local_inputs'])
 statement=next(n for n in oldstage.body if isinstance(n,ast.If));statement.test.comparators[0]=y
 assert ast.dump(oldstage,include_attributes=False)==ast.dump(newstage,include_attributes=False)
 # Exercise actual streaming extraction. This fixture is a tar protocol test,
 # never a model binary or GPU test.
 import io,tarfile,sys,types
 def archive_bytes(kind):
  buffer=io.BytesIO();payload=b'private-stage-fixture\n'
  with tarfile.open(fileobj=buffer,mode='w')as tar:
   for name in p['local_inputs']:
    if kind=='missing' and name=='tokens.json':continue
    info=tarfile.TarInfo('../escape'if kind=='traversal'and name=='tokens.json'else name)
    data=payload+b'bad'if kind=='bad-size'and name=='tokens.json'else payload
    if kind=='symlink'and name=='tokens.json':info.type=tarfile.SYMTYPE;info.linkname='outside';tar.addfile(info);continue
    if kind=='hash'and name=='tokens.json':data=b'X'*len(payload)
    info.size=len(data);tar.addfile(info,io.BytesIO(data))
    if kind=='duplicate'and name=='tokens.json':tar.addfile(info,io.BytesIO(data))
  return buffer.getvalue(),payload
 original_stdin=m.sys.stdin
 stage_controls=[]
 try:
  for kind in ['valid','missing','traversal','bad-size','symlink','hash','duplicate']:
   raw,payload=archive_bytes(kind);root=Path(d)/('stage-'+kind);root.mkdir()
   q={'staged_sha256':{k:hashlib.sha256(payload).hexdigest()for k in p['local_inputs']},'staged_sizes':{k:len(payload)for k in p['local_inputs']}}
   m.sys.stdin=types.SimpleNamespace(buffer=io.BytesIO(raw))
   try:m.stage_bundle(root,q)
   except Exception:
    assert kind!='valid',kind;stage_controls.append(kind)
   else:
    assert kind=='valid',kind
    assert set(x.name for x in root.iterdir())==set(p['local_inputs'])
    assert all(x.read_bytes()==payload for x in root.iterdir())
 finally:m.sys.stdin=original_stdin
 # Main changes only the two masked invocations' path; no ownership, failure,
 # retirement or exception flow is changed.
 oldmain=ast.get_source_segment((E/'r636-q2-code-global32-model256k/window-runner.py').read_text(),a['main'])
 newmain=ast.get_source_segment((H/'window-runner.py').read_text(),b['main'])
 assert newmain==oldmain.replace("str(root / 'qwen-bench')", "str(root / name)")
 review=mod('new_review',H/'review.py');core=mod('new_core',H/'core-case.py')
 assert m.expected_specs()==review.expected_specs()==p['case_specs']
 for i,s in enumerate(p['case_specs']):
  args,env=core.case_arguments(absent,i,p)
  assert str(absent/s['binary'])in args and 'LIE_DIAG_ATTENTION_UNIFORM_KEYS' not in env
  assert '--mtp'not in args and args[args.index('--prefill-chunk')+1]=='2048'
  assert args[args.index('--gen-tokens')+1]==str(s['tg'])
  assert core.command_record(absent,i,p)['same_binary']is False
  assert core.command_record(absent,i,p)['env_delta']==review.environment(i,p,absent)
 # Reject every fixed scope field, including fields not singled out above.
 fixed_node=next(n for n in ast.parse((H/'window-runner.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='validate_scope')
 fixed=ast.literal_eval(next(n.value for n in fixed_node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fixed' for t in n.targets)))
 for key in fixed:
  q=copy.deepcopy(p);q[key]=0 if p[key] is None else None;refuse('fixed-'+key,q)
 # Exercise the actual new command reader for both saved normal executables.
 command_root=Path(d)/'command-reader';command_root.mkdir()
 for i,spec in enumerate(p['case_specs']):
  stem=str(i)+'-'+spec['name'];record=core.command_record(command_root,i,p)
  path=command_root/(stem+'-command.json');path.write_text(json.dumps(record))
  (command_root/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  assert review.command(command_root,i,p)==record
  bad=copy.deepcopy(record);bad['env_delta']['LIE_DIAG_ATTENTION_UNIFORM_KEYS']='1';path.write_text(json.dumps(bad))
  try:review.command(command_root,i,p)
  except AssertionError:controls.append('private-attention-selector-'+str(i))
  else:raise AssertionError('Private selector accepted in normal model test')
 # Re-use actual closed R628 walks as a CPU reader regression; no inference.
 prior=E/'r628-ssm-lds-layout-normal8k';root=prior/read(prior/'window-plan.json')['label']
 w=mod('walk_reader',H/'walk-review.py');q=read(prior/'window-plan.json')
 saved=read(root/'independent-review.json');expected=saved['runs'][0]['points']
 witness=[x['native_output_ids']for x in expected]
 assert w.walk(root,'2-control-warmup',q,witness)==expected
 # Run the NEW128-frontier plan against an actual hash-verified closed walk.
 # This is CPU reader regression evidence, not a new GPU/model measurement.
 long=E/'r623-ssm-lds-colour-model256k';lp=read(long/'window-plan.json');lr=long/lp['label'];strong=read(lr/'strong-closure.json')
 raw=lr/'2-control-warmup.jsonl';assert sha(raw)==strong['artifact_hashes'][raw.name]
 fullref=read(R/p['local_inputs']['reference-frontiers.json']);fullwitness=[x['native_output_ids']for x in fullref['points']]
 assert len(fullwitness)==128 and [x['context']for x in fullref['points']]==p['depths']
 current=w.walk(lr,'2-control-warmup',p,fullwitness)
 assert len(current)==128 and [x['native_output_ids']for x in current]==fullwitness
 for wrong in [dict(p,expected_event_counts=p['expected_attention_dispatch_counts']),dict(p,depths=p['depths'][:4])]:
  try:w.walk(lr,'2-control-warmup',wrong,fullwitness)
  except (AssertionError,IndexError):pass
  else:raise AssertionError('Wrong long frontier/event contract accepted')
 # Actual closed native trace: required attention counts and exact geometry.
 import csv,subprocess,sys
 profile=mod('attention_profile',H/'profile-review.py')
 closed=E/'r758-q8-cu-normal-model256k';cp=read(closed/'window-plan.json');cr=closed/cp['label']
 strong=read(cr/'strong-closure.json');trace,=list((cr/'1-profile-candidate-262144-profile').rglob('*_kernel_trace.csv'))
 assert sha(trace)==strong['artifact_hashes'][str(trace.relative_to(cr))]
 native=profile.trace_check(trace,False,p,262144)
 assert native['target_calls']==1524 and native['actual_prefill_chunks']==128
 assert [x['frontier']for x in native['chunks']if x['late_V']][0]==67584
 assert sum(x['native_dense_calls']for x in native['chunks'])==12
 assert sum(x['native_early_calls']for x in native['chunks'])==372
 assert sum(x['native_late_calls']for x in native['chunks'])==1152
 trace_controls=[]
 try:profile.trace_check(trace,True,p,262144)
 except AssertionError:trace_controls.append('missing-private-launches')
 else:raise AssertionError('Native trace qualified as candidate')
 with trace.open()as stream:
  reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
 # Name-only CPU fixture for checker discrimination. Never actual launch proof.
 fake=copy.deepcopy(rows)
 for row in fake:
  if row['Kernel_Name']==p['native_attention_kernel']:row['Kernel_Name']=p['candidate_attention_kernel']
  elif row['Kernel_Name']==p['native_early_kernel']:row['Kernel_Name']=p['candidate_early_kernel']
 target=Path(d)/'synthetic-candidate.csv'
 def write(rows):
  with target.open('w')as stream:
   writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 write(fake);synthetic=profile.trace_check(target,True,p,262144)
 assert synthetic['first_candidate_frontier']==4096
 assert profile.compare_profiles(native,synthetic)['closure_residual_ns']==0
 first=next(i for i,row in enumerate(fake)if row['Kernel_Name']==p['candidate_attention_kernel'])
 early=next(i for i,row in enumerate(fake)if row['Kernel_Name']==p['candidate_early_kernel'])
 for kind in ['early-private','missing-late','wrong-grid','duplicate-dispatch','unknown-attention','decode-private','other-grid']:
  changed=copy.deepcopy(fake)
  if kind=='early-private':changed[early]['Kernel_Name']=p['candidate_attention_kernel']
  elif kind=='missing-late':del changed[first]
  elif kind=='wrong-grid':changed[first]['Grid_Size_X']='256'
  elif kind=='duplicate-dispatch':changed[first]['Dispatch_Id']=changed[first-1]['Dispatch_Id']
  elif kind=='unknown-attention':changed[first]['Kernel_Name']=p['candidate_attention_kernel'].replace('2048u>','8192u>')
  elif kind=='decode-private':changed[-1]['Kernel_Name']=p['candidate_attention_kernel']
  else:changed[first-1]['Grid_Size_X']=str(int(changed[first-1]['Grid_Size_X'])+256)
  write(changed)
  try:
   proof=profile.trace_check(target,True,p,262144)
   profile.compare_profiles(native,proof)
  except AssertionError:trace_controls.append(kind)
  else:raise AssertionError('Bad attention trace accepted: '+kind)
 assert len(trace_controls)==8
 # Actual host child failure must propagate without reclassifying a successful
 # CPU fixture as inference. No remote process or model is launched here.
 drive=mod('owned_driver',H/'drive-window.py')
 result=drive.supervise([sys.executable,'-B','-c','raise SystemExit(7)'],'CPU-failure-control',5,heartbeat=1)
 assert result['actual_child_exit_code']==7 and not result['timeout']and result['error']is None
 out=dict(passed=True,CPU_only=True,GPU_used=False,plan_sha256=sha(H/'method-draft.json'),
  negative_controls=controls,unchanged_owned_helpers=preserved,actual_streaming_stage_checked=True,
  stage_negative_controls=stage_controls,owned_helpers_and_main_flow_preserved=True,
  actual_closed_walk_reader_replayed=True,actual_closed_full256K_walk_and_native_trace_replayed=True,
  full_frontiers=128,native_attention_late_calls=1152,attention_trace_negative_controls=trace_controls,
  synthetic_trace_is_GPU_evidence=False,actual_nonzero_child_exit_preserved=True,
  source_sha256={f.name:sha(f)for f in H.glob('*.py')})
 (H/'method-checks.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(dict(passed=True,negative_controls=len(controls),stage_controls=len(stage_controls),
  trace_controls=len(trace_controls),owned_helpers=len(preserved),GPU_used=False)))
