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
 for k in ['label','schema','hypothesis','isolation','cpu_limit_mc','whole_seconds','context','tg','chunk','same_binary','same_executable_path','normal_default_changed','model_path','normal_cache','lease_policy','leases','ports','quality_assessed','profile_depths','variant_environment_by_arm','expected_event_counts','loaded_image_scope_by_arm','loaded_image_sources_by_arm','expected_identity','expected_build_info','native_q2_kernel','candidate_q2_kernel','expected_image']:
  q=copy.deepcopy(p);v=q[k]
  q[k]=not v if type(v)is bool else v+1 if type(v)is int else v+'bad'if type(v)is str else []if type(v)is dict else {'bad':1}
  refuse(k,q)
 for key in ['local_inputs','staged_sha256','staged_sizes']:
  for n in ['qwen-bench','review.py','expected-parent.hsaco','expected-candidate.hsaco']:
   q=copy.deepcopy(p);del q[key][n];refuse(key+'-missing-'+n,q)
 q=copy.deepcopy(p);q['staged_sha256']['qwen-bench']='0'*64;refuse('different-model-binary',q)
 for role in ['parent','candidate']:
  q=copy.deepcopy(p);q['staged_sha256']['expected-'+role+'.hsaco']='0'*64;refuse('different-'+role+'-image',q)
 q=copy.deepcopy(p);q['method_only_draft']=False;refuse('draft-admission',q)
 old=ast.parse((E/'r628-ssm-lds-layout-normal8k/window-runner.py').read_text());new=ast.parse((H/'window-runner.py').read_text());a={n.name:n for n in old.body if isinstance(n,ast.FunctionDef)};b={n.name:n for n in new.body if isinstance(n,ast.FunctionDef)}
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
 oldmain=ast.get_source_segment((E/'r628-ssm-lds-layout-normal8k/window-runner.py').read_text(),a['main'])
 newmain=ast.get_source_segment((H/'window-runner.py').read_text(),b['main'])
 assert newmain==oldmain.replace("str(root / name), '--suite'", "str(root / 'qwen-bench'), '--suite'")
 review=mod('new_review',H/'review.py');core=mod('new_core',H/'core-case.py')
 assert m.expected_specs()==review.expected_specs()==p['case_specs']
 for i,s in enumerate(p['case_specs']):
  args,env=core.case_arguments(absent,i,p)
  assert str(absent/'qwen-bench')in args and env['LIE_DIAG_Q2_CODE_GLOBAL32']==('1'if s['candidate']else'0')
  assert '--mtp'not in args and args[args.index('--prefill-chunk')+1]=='2048'
  assert args[args.index('--gen-tokens')+1]==str(s['tg'])
  assert core.command_record(absent,i,p)['same_binary']is True
  assert core.command_record(absent,i,p)['env_delta']==review.environment(i,p,absent)
 # Re-use actual closed R628 walks as a CPU reader regression; no inference.
 prior=E/'r628-ssm-lds-layout-normal8k';root=prior/read(prior/'window-plan.json')['label']
 w=mod('walk_reader',H/'walk-review.py');q=read(prior/'window-plan.json')
 saved=read(root/'independent-review.json');expected=saved['runs'][0]['points']
 witness=[x['native_output_ids']for x in expected]
 assert w.walk(root,'2-control-warmup',q,witness)==expected
 # Test the NEW event contract on the actual four-frontier R634 output,
 # not only on an older plan. This catches the prior event/dispatch confusion.
 rawroot=E/'r634-q2-code-global32-model8k/lie-q2-code-global32-model8k-20261030-r634'
 current=w.walk(rawroot,'2-control-warmup',p,witness)
 assert len(current)==4 and [x['native_output_ids']for x in current]==witness
 bad=dict(p,expected_event_counts=p['expected_q2_dispatch_counts'])
 try:w.walk(rawroot,'2-control-warmup',bad,witness)
 except AssertionError:pass
 else:raise AssertionError('Dispatch counts accepted as bench event contract')
 # The Q2 trace checker is the exact exercised R455 reader with labels only.
 oldprof=(E/'r455-q2-fixed-surface-same-binary256k/profile-review.py').read_text()
 assert (H/'profile-review.py').read_text()==oldprof.replace('fixed_surface','code_global32').replace('fixed_q2_calls','global32_q2_calls')
 out=dict(passed=True,CPU_only=True,GPU_used=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=controls,unchanged_owned_helpers=preserved,actual_streaming_stage_checked=True,stage_negative_controls=stage_controls,owned_helpers_and_main_flow_preserved=True,actual_closed_walk_reader_replayed=True,source_sha256={f.name:sha(f)for f in H.glob('*.py')})
 (H/'method-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,negative_controls=len(controls),owned_helpers=len(preserved),GPU_used=False)))
