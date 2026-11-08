# SPDX-License-Identifier: MIT
"""CPU-only scope, transport and real failure-status controls for normal gates."""
import ast,copy,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r870-q8-weight-hint-model256k'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def funcs(path):return {n.name:ast.get_source_segment(path.read_text(),n)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
p=read(H/'method-draft.json');keeper=load('normal_model_keeper',H/'window-runner.py');case=load('normal_model_case',H/'core-case.py')
a,b=funcs(OLD/'window-runner.py'),funcs(H/'window-runner.py')
assert a.keys()==b.keys();changed={n for n in a if a[n]!=b[n]}
assert changed<={'stage_bundle','validate_scope','validate_preflight','main'}
old='env=dict(masked,LIE_DIAG_Q8_WEIGHT_CACHE_HINT=str(preflight_index))'
assert a['main'].replace(old,'env=masked')==b['main']
assert set(a)-changed=={'run_command', 'stat', 'event', 'proc_group', 'retire_group', 'sha_file', 'precheck', 'proc_start', 'abort_signal', 'kfd', 'save', 'digest', 'group_members', 'now', 'owned_kfd_snapshot', 'thermal', 'receive_plan', 'observe'}
rejected=[]
def reject(label,call):
 try:call()
 except(AssertionError,ValueError,RuntimeError,KeyError,TypeError,IndexError,tarfile.TarError):rejected.append(label)
 else:raise AssertionError('Invalid CPU fixture accepted: '+label)
with tempfile.TemporaryDirectory(prefix='CPU-normal-gates-',dir=H)as temporary:
 root=Path(temporary);absent=root/'absent';keeper.validate_scope(p,absent,method_only=True)
 reject('draft',lambda:keeper.validate_scope(p,absent));reject('existing',lambda:keeper.validate_scope(p,root,method_only=True))
 tree=ast.parse(b['validate_scope']);expected=ast.literal_eval(next(n.value for n in tree.body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets)))
 for k,v in expected.items():
  bad=copy.deepcopy(p)
  if type(v)is bool:bad[k]=not v
  elif type(v)is int:bad[k]=v+1
  elif type(v)is str:bad[k]=v+'-wrong'
  elif type(v)is dict:bad[k]['extra']=True
  elif type(v)is list:bad[k].append('extra')
  else:raise AssertionError(k)
  reject('scope-'+k,lambda bad=bad:keeper.validate_scope(bad,absent,method_only=True))
 raw=(H/'method-draft.json').read_bytes();want=hashlib.sha256(raw).hexdigest()
 def receive(data,digest=want):
  keeper.sys=types.SimpleNamespace(argv=['keeper',digest],stdin=types.SimpleNamespace(buffer=io.BytesIO(data)));return keeper.receive_plan()
 frame=len(raw).to_bytes(8,'big')+raw;assert receive(frame)==(raw,p)
 for label,bits in [('zero',bytes(8)),('large',(1048577).to_bytes(8,'big')),('short',frame[:-1])]:reject('frame-'+label,lambda bits=bits:receive(bits))
 reject('frame-hash',lambda:receive(frame,'0'*64))
 small=copy.deepcopy(p);payload=b'CPU-only fixture; never executed';small['staged_sha256']={n:hashlib.sha256(payload).hexdigest()for n in p['local_inputs']};small['staged_sizes']={n:len(payload)for n in p['local_inputs']}
 def archive(rows):
  data=io.BytesIO()
  with tarfile.open(fileobj=data,mode='w')as dest:
   for name,bits,kind in rows:
    m=tarfile.TarInfo(name);m.size=len(bits);m.type=kind;dest.addfile(m,io.BytesIO(bits)if m.isfile()else None)
  data.seek(0);return data
 rows=[(n,payload,tarfile.REGTYPE)for n in sorted(p['local_inputs'])]
 stage=root/'stage';stage.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=archive(rows)));keeper.stage_bundle(stage,small)
 assert all((stage/n).read_bytes()==payload for n in p['local_inputs'])
 for name,variant in [('missing',rows[:-1]),('duplicate',rows+[rows[0]]),('traversal',[('../escape',payload,tarfile.REGTYPE)]+rows[1:]),('symlink',[(rows[0][0],b'',tarfile.SYMTYPE)]+rows[1:]),('hash',[(rows[0][0],b'x'*len(payload),tarfile.REGTYPE)]+rows[1:])]:
  target=root/name;target.mkdir();keeper.sys=types.SimpleNamespace(stdin=types.SimpleNamespace(buffer=archive(variant)));reject('archive-'+name,lambda target=target:keeper.stage_bundle(target,small))
 info=p['preflight_identities']['fixture-control'];keeper.validate_preflight(info,'fixture-control');keeper.validate_preflight(info,'fixture-candidate')
 for k,v in [('mode','mtp'),('execution','direct'),('suite','lite'),('synthetic',True),('extra',True)]:reject('identity-'+k,lambda k=k,v=v:keeper.validate_preflight(dict(info,**{k:v}),'fixture-control'))
 os.environ['LIE_DIAG_Q8_WEIGHT_CACHE_HINT']='1';os.environ['LD_PRELOAD']='CPU-invalid'
 for i,sp in enumerate(p['case_specs']):
  argv,env=case.arguments(root,i,p)
  assert '--mtp'not in argv and argv[0]==str(root/sp['fixture'])
  assert not any(k.startswith('LIE_DIAG_Q8_WEIGHT_CACHE_HINT')for k in env)and 'LD_PRELOAD'not in env
  assert argv[argv.index('--ctx-start')+1]=='2048'and argv[argv.index('--ctx-max')+1]=='262144'and argv[argv.index('--gen-tokens')+1]=='128'
 del os.environ['LIE_DIAG_Q8_WEIGHT_CACHE_HINT'];del os.environ['LD_PRELOAD']
 failed=root/'failed-child';failed.mkdir();fake=failed/'fixture-control';fake.write_text('#!'+sys.executable+'\nraise SystemExit(7)\n');fake.chmod(0o500)
 bad=copy.deepcopy(p);assert p['case_specs'][0]['fixture']=='fixture-control';(failed/'plan.json').write_text(json.dumps(bad))
 for role in ['cu','hint']:(failed/('expected-'+role+'.hsaco')).write_bytes(b'CPU-only')
 child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(failed),'0'],capture_output=True,timeout=20)
 ex=read(failed/'0-control-warmup-exit.json');assert child.returncode==ex['actual_exit_code']==ex['model_exit_code']==7
old_plan=read(OLD/'window-plan.json');saved=OLD/old_plan['label']
walk=load('unchanged_full_canonical_walk',H/'walk-review.py')
assert(H/'walk-review.py').read_bytes()==(OLD/'walk-review.py').read_bytes()
actual=walk.walk(saved,'0-control-warmup',p,None)
assert len(actual)==128 and [x['context']for x in actual]==p['depths']
assert all(x['prefill_ns']>0 and x['decode_ns']>0 for x in actual)
result=dict(passed=True,CPU_only=True,GPU_used=False,plan_sha256=sha(H/'method-draft.json'),negative_controls=rejected,
 unchanged_owned_helpers=sorted(set(a)-changed),only_private_preflight_env_removed_from_main=True,
 actual_nonzero_child_exit_preserved=True,saved_full128_frontier_walk_replayed=True,canonical_reader_byte_exact=True,local_HIP_preflight_executed=False,
 source_sha256={f.name:sha(f)for f in H.glob('*.py')},future_grant=False)
(H/'method-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,negative_controls=len(rejected),unchanged_owned_helpers=len(result['unchanged_owned_helpers']),GPU_used=False)))
