# SPDX-License-Identifier: MIT
"""Frozen fresh-process warmup+ABBA, no profiler or added hot observer."""
import hashlib,importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path

def main(root):
 read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 p=read(root/'plan.json');assert sha(root/'plan.json')==read(root/'admission.json')['plan_sha256']
 for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
 preflight=[]
 for arm,client in p['model_clients'].items():
  assert sha(Path(client['path']))==client['sha256']
  for mode in ('ar','mtp'):
   argv=[client['path'],'--suite','core','--build-info']+(['--mtp']if mode=='mtp'else[])
   env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
   with(root/('masked-'+arm+'-'+mode+'.stdout')).open('xb')as out,(root/('masked-'+arm+'-'+mode+'.stderr')).open('xb')as err:
    code=subprocess.run(argv,env=env,stdout=out,stderr=err,timeout=30).returncode
   preflight.append(dict(arm=arm,mode=mode,actual_exit_code=code,GPU_masked=True))
   (root/'masked-preflights.json').write_text(json.dumps(preflight,indent=2)+'\n');assert code==0
 for index,spec in enumerate(p['case_specs']):
  name=spec['name'];stem=f'{index:02d}-'+name;images=root/(stem+'-images');images.mkdir()
  for role in('parent','candidate'):shutil.copyfile(root/'expected-small.hsaco',images/('expected-'+role+'.hsaco'))
  env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_','ROCPROF_','HSA_'))}
  for key in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH'):env.pop(key,None)
  delta=dict(p['fixed_environment'],LIE_DIAG_CODEOBJECT_DIRECTORY=str(images))
  env.update(delta,LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  command=dict(argv=p['case_argv'][name],env_delta=delta,arm=spec['arm'],mode=spec['mode'],
   warmup=spec['warmup'],measured=spec['measured'],profiled=False,task_quality_assessed=False)
  (root/(stem+'-command.json')).write_text(json.dumps(command,indent=2)+'\n')
  status=dict(actual_exit_code=None,model_exit_code=None,timed_out=False,error=None,model_inference=True)
  started=time.monotonic()
  try:
   with(root/(stem+'.log')).open('xb')as out:
    code=subprocess.run(command['argv'],env=env,stdout=out,stderr=subprocess.STDOUT,timeout=p['per_model_seconds']).returncode
   status['model_exit_code']=status['actual_exit_code']=code
  except subprocess.TimeoutExpired as error:status.update(actual_exit_code=124,timed_out=True,error=repr(error))
  except BaseException as error:status.update(actual_exit_code=1,error=repr(error))
  status['elapsed_seconds']=time.monotonic()-started
  (root/(stem+'-exit.json')).write_text(json.dumps(status,indent=2)+'\n')
  assert status['actual_exit_code']==0 and not status['timed_out']and status['error']is None
  masked=dict(env,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
  with(root/(stem+'-storage.stdout')).open('xb')as out,(root/(stem+'-storage.stderr')).open('xb')as err:
   code=subprocess.run([sys.executable,'-B',str(root/'storage-inspect.py'),str(root),stem],env=masked,stdout=out,stderr=err,timeout=45).returncode
  assert code==0,'Original source/cache check failed'
  s=importlib.util.spec_from_file_location('per_case_cost_review',root/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
  proof=m.case(root,index,p)
  (root/(stem+'-case-review.json')).write_text(json.dumps(proof,indent=2)+'\n')
  print(json.dumps(dict(case=index,name=name,arm=spec['arm'],mode=spec['mode'],actual_exit_code=status['actual_exit_code'],case_review_passed=True)),flush=True)
 for arm,client in p['model_clients'].items():assert sha(Path(client['path']))==client['sha256']
 return 0
if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1])))
