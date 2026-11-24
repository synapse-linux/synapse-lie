# SPDX-License-Identifier: MIT
"""One canonical shared-core request, host metadata capture only; no timing claim."""
import importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path

def case_arguments(r,index,p):
 assert type(index)is int and index in[0,1]
 stem=str(index)+'-'+p['cases'][index]
 env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))}
 env.update(p['fixed_environment'])
 env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')))
 argv=[str(r/'fixture-bench'),'--model',p['model_path'],'--output',str(r/(stem+'.jsonl')),'--rope-scaling','yarn2','--prefill-chunk','2048','--users','1','--warmups','0','--ignore-eos','--kv-live-session-cache','off','--suite','corpus-walk-core','--tokens-file',str(r/'tokens.json'),'--ctx-alloc','262273','--ctx-start','2048','--ctx-max','2048','--step-incr','2048','--gen-tokens','1','--repetitions','1','--kv-cache-ram-mb','0','--restore','auto']
 env['LIE_DIAG_OUTPUT_COMPLETE_TILE']=str(index)
 return argv,env

def command_record(r,index,p):
 argv,env=case_arguments(r,index,p)
 return dict(argv=argv,env_delta={k:v for k,v in env.items()if k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))or k in ['LC_ALL','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},diagnostic=True,performance_assessed=False,quality_assessed=False,MTP_optimization_paused=True)

def main():
 r=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((r/'plan.json').read_text());stem=str(index)+'-'+p['cases'][index]
 image=r/(stem+'-images');image.mkdir()
 for role in ['parent','candidate']:shutil.copyfile(r/('expected-'+role+'.hsaco'),image/('expected-'+role+'.hsaco'))
 argv,env=case_arguments(r,index,p);(r/(stem+'-command.json')).write_text(json.dumps(command_record(r,index,p),indent=2)+'\n')
 started=time.monotonic();model_code=None;code=1;error=None;gate=None;timed_out=False
 try:
  masked=dict(env,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
  subprocess.run([sys.executable,'-B',str(r/'storage-inspect.py'),str(r),'created'],env=masked,check=True,timeout=30)
  with(r/(stem+'.log')).open('xb')as out:model_code=subprocess.run(argv,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=p['per_command_seconds']-15).returncode
  code=model_code
  if code==0:
   masked=dict(env,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1');subprocess.run([sys.executable,'-B',str(r/'storage-inspect.py'),str(r),stem],env=masked,check=True,timeout=30)
   (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None))+'\n')
   s=importlib.util.spec_from_file_location('frozen_review',r/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
   proof=m.check_case(r,p,index);(r/(stem+'-case-review.json')).write_text(json.dumps(proof,indent=2)+'\n');gate=0
 except subprocess.TimeoutExpired as exc:code=124;timed_out=True;error=repr(exc)
 except BaseException as exc:code=1;gate=1 if model_code==0 else None;error=repr(exc)
 (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=code,model_exit_code=model_code,model_timed_out=timed_out,error=error,independent_case_review_exit=gate,elapsed_s=time.monotonic()-started))+'\n')
 return code
if __name__=='__main__':raise SystemExit(main())
