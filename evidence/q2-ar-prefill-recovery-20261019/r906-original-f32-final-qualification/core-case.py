# SPDX-License-Identifier: MIT
"""Numerics gate first, then actual launch/image proof and final fixed2K ABBA."""
import hashlib,importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1]);read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(root/'plan.json');assert sha(root/'plan.json')==read(root/'admission.json')['plan_sha256']
for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
s=importlib.util.spec_from_file_location('final_gate_reader',root/'review.py');review=importlib.util.module_from_spec(s);s.loader.exec_module(review)
for x in [p['numerical_client'],*p['model_clients'].values()]:assert sha(Path(x['path']))==x['sha256']
pre=[]
for arm,client in p['model_clients'].items():
 for mode in ('ar','mtp'):
  env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
  argv=[client['path'],'--suite','core','--build-info']+(['--mtp']if mode=='mtp'else[])
  with(root/('masked-'+arm+'-'+mode+'.stdout')).open('xb')as out,(root/('masked-'+arm+'-'+mode+'.stderr')).open('xb')as err:
   code=subprocess.run(argv,env=env,stdout=out,stderr=err,timeout=30).returncode
  pre.append(dict(arm=arm,mode=mode,GPU_masked=True,actual_exit_code=code));(root/'masked-preflights.json').write_text(json.dumps(pre,indent=2)+'\n');assert code==0

def environment(images=None):
 env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_','ROCPROF_','HSA_'))}
 for key in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH'):env.pop(key,None)
 env.update(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if images is not None:env['LIE_DIAG_CODEOBJECT_DIRECTORY']=str(images)
 return env

(root/'inputs').mkdir()
for name,x in p['reused_inputs'].items():
 path=Path(x['path']);assert path.stat().st_size==x['bytes']and sha(path)==x['sha256'];shutil.copyfile(path,root/name)
r=dict(passed=False,commands=[])
for i,role in enumerate(('router','alpha-beta')):
 stem=f'array-{i}-{role}';argv=[p['profiler_path'],'--kernel-trace','--hip-trace','--output-format','csv','json','--output-directory',str(root/(stem+'-trace')),'--',p['numerical_client']['path'],str(root/'inputs'/(role+'.original-f32.bin')),role,'2048','prefill',str(root/stem)]
 started=time.monotonic();code=None;timed=False
 with(root/(stem+'.jsonl')).open('xb')as out,(root/(stem+'.stderr')).open('xb')as err:
  try:code=subprocess.run(argv,env=environment(),stdout=out,stderr=err,timeout=120).returncode
  except subprocess.TimeoutExpired:code=124;timed=True
 r['commands'].append(dict(index=i,role=role,actual_exit_code=code,timed_out=timed,elapsed_s=time.monotonic()-started))
 (root/'numerical-result.json').write_text(json.dumps(r,indent=2)+'\n');assert code==0 and not timed
r['passed']=True;(root/'numerical-result.json').write_text(json.dumps(r,indent=2)+'\n')
arrays=review.numerical(root,p);assert arrays['passed'];(root/'numerical-gate.json').write_text(json.dumps(arrays,indent=2)+'\n')
print(json.dumps(dict(event='actual_GPU_numerical_gate_passed',outputs=arrays['outputs_checked'])),flush=True)

def run_model(stem,argv,arm,profiled):
 images=root/(stem+'-images');images.mkdir()
 source=root/('expected-candidate.hsaco'if arm=='original-f32'else'expected-control.hsaco')
 for name in('parent','candidate'):shutil.copyfile(source,images/('expected-'+name+'.hsaco'))
 env=environment(images);delta=dict(p['fixed_environment'],LIE_DIAG_CODEOBJECT_DIRECTORY=str(images))
 (root/(stem+'-command.json')).write_text(json.dumps(dict(argv=argv,env_delta=delta,arm=arm,profiled=profiled),indent=2)+'\n')
 status=dict(actual_exit_code=None,timed_out=False,error=None);started=time.monotonic()
 try:
  with(root/(stem+'.log')).open('xb')as out:status['actual_exit_code']=subprocess.run(argv,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=p['per_model_seconds']).returncode
 except subprocess.TimeoutExpired as error:status.update(actual_exit_code=124,timed_out=True,error=repr(error))
 except BaseException as error:status.update(actual_exit_code=1,error=repr(error))
 status['elapsed_s']=time.monotonic()-started;(root/(stem+'-exit.json')).write_text(json.dumps(status,indent=2)+'\n')
 assert status['actual_exit_code']==0 and not status['timed_out']and status['error']is None
 return env

for index,mode in enumerate(('ar','mtp')):
 stem='profile-'+mode;run_model(stem,p['profile_argv'][mode],'original-f32',True)
 proof=review.profile(root,p,index);assert proof['passed'];(root/(stem+'-review.json')).write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(event='model_launch_image_gate_passed',mode=mode)),flush=True)
for index,spec in enumerate(p['case_specs']):
 stem=f'{index:02d}-'+spec['name'];env=run_model(stem,p['case_argv'][spec['name']],spec['arm'],False)
 masked=dict(env,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
 with(root/(stem+'-storage.stdout')).open('xb')as out,(root/(stem+'-storage.stderr')).open('xb')as err:
  code=subprocess.run([sys.executable,'-B',str(root/'storage-inspect.py'),str(root),stem],env=masked,stdout=out,stderr=err,timeout=45).returncode
 assert code==0
 proof=review.cost_case(root,index,p);(root/(stem+'-case-review.json')).write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(event='cost_case_passed',name=spec['name'])),flush=True)
for x in [p['numerical_client'],*p['model_clients'].values()]:assert sha(Path(x['path']))==x['sha256']
