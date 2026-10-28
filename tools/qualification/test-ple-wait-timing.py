# SPDX-License-Identifier: MIT
"""Exercise real C17 wrapper ABI and rejecting record controls; CPU-only mocks."""
import copy,importlib.util,json,os,subprocess,sys,tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('ple_wait_reader',Path(__file__).with_name('review-ple-wait-timing.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
binary=Path(sys.argv[1]);rejected=[]
def reject(name,fn):
 try:fn()
 except(AssertionError,ValueError,KeyError):rejected.append(name)
 else:raise AssertionError('Accepted '+name)
with tempfile.TemporaryDirectory(prefix='CPU-ple-observer-')as tmp:
 path=Path(tmp)/'records.log';positive=None
 for mode in ['direct','stage','refuse','nonblocking','small','io','mismatch','failed-upload','overwrite','overflow']:
  child=subprocess.run([str(binary),mode],capture_output=True,text=True,timeout=20)
  assert child.returncode==0,(mode,child.stdout,child.stderr)
  info=json.loads(child.stdout);assert info['CPU_fixture']and not info['GPU_used']
  path.write_text(child.stderr)
  if mode in ['direct','stage','mismatch']:
   result=m.check(path,1);assert result['passed']and result['root_requests']==1
   assert info['copy_calls']==(3 if mode=='mismatch'else 1)
   if mode=='stage':assert len([x for x in child.stderr.splitlines()if x.startswith('LIE_PLE_WAIT ')])==2
   if mode=='direct':positive=child.stderr
  elif mode in ['small','nonblocking']:
   assert not any(x.startswith(('LIE_PLE_WAIT ','LIE_PLE_UPLOAD '))for x in child.stderr.splitlines())
   reject(mode+' cannot qualify empty evidence',lambda:m.check(path,1))
  else:reject(mode+' observer outcome',lambda:m.check(path,1))
 assert positive
 lines=positive.splitlines();wait=json.loads(next(x.split(' ',1)[1]for x in lines if x.startswith('LIE_PLE_WAIT ')));upload=json.loads(next(x.split(' ',1)[1]for x in lines if x.startswith('LIE_PLE_UPLOAD ')))
 def check(w,u):path.write_text('LIE_PLE_WAIT '+json.dumps(w)+'\nLIE_PLE_UPLOAD '+json.dumps(u)+'\n');return m.check(path,1)
 for name,edit in [('ABI',lambda w,u:w.__setitem__('abi',2)),('unknown-source',lambda w,u:w.__setitem__('source','other')),('ready-zero',lambda w,u:w.__setitem__('ready_ns',0)),('ready-after-return',lambda w,u:w.__setitem__('ready_ns',w['end_ns']+1)),('zero-clock',lambda w,u:w.__setitem__('begin_ns',0)),('marker-failure',lambda w,u:w.__setitem__('marker_push',-1)),('unpaired-old-upload',lambda w,u:w.__setitem__('overwritten_upload',9)),('unknown-parent',lambda w,u:w.__setitem__('parent',9)),('bad-upload-reference',lambda w,u:u.__setitem__('read_id',9)),('wrong-bytes',lambda w,u:u.__setitem__('bytes',u['bytes']+4)),('missing-device-pointer',lambda w,u:u.__setitem__('dst',0)),('upload-before-ready',lambda w,u:u.__setitem__('begin_ns',w['end_ns']-1)),('failed-upload-record',lambda w,u:u.__setitem__('rc',1))]:
  w,u=copy.deepcopy(wait),copy.deepcopy(upload);edit(w,u);reject(name,lambda:check(w,u))
 path.write_text(positive+positive);reject('duplicate events',lambda:m.check(path,1))
 path.write_text(positive);reject('missing requested root',lambda:m.check(path,4));reject('zero requested roots',lambda:m.check(path,0))
 print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,real_host_wrapper_cases=10,negative_controls=rejected,ABI_values_and_outcomes_preserved=True,no_CPU_model_forward=True)),flush=True)
