# SPDX-License-Identifier: MIT
"""Canonical shared-core walk; explicit binary/selector/image per frozen case."""
import importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path

def case_arguments(r,index,p):
 spec=p['case_specs'][index];stem=str(index)+'-'+spec['name']
 env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))}
 env.update(p['fixed_environment'])
 env['LIE_DIAG_SSM_Q8_BUFFER']='0'
 env['LIE_DIAG_SSM_LDS_COLOUR']='0'
 env['LIE_DIAG_HC_UP_PANEL']='1'if spec['candidate']else'prepared-native'
 env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')),LIE_DIAG_IQ2_NARROW_COMMIT='0')
 assert 'LIE_DIAG_IQ2_FEATURE_LONG_CONTEXT'not in env and 'LIE_DIAG_IQ2_FEATURE_WIDE'not in env and 'LIE_DIAG_IQ2_DIRECT_COMMIT'not in env and 'LIE_QWEN_PLE_CONTEXT_RETENTION'not in env
 argv=[str(r/spec['binary']),'--model',p['model_path'],'--output',str(r/(stem+'.jsonl')),'--rope-scaling','yarn2','--prefill-chunk','2048','--users','1','--warmups','0','--ignore-eos','--kv-live-session-cache','off','--suite','corpus-walk-core','--tokens-file',str(r/'tokens.json'),'--ctx-alloc','262273','--ctx-start',str(spec['start']),'--ctx-max',str(spec['maximum']),'--step-incr','2048','--gen-tokens',str(spec['tg']),'--repetitions','1','--kv-cache-ram-mb','0','--restore','auto']
 if spec['profiled']:argv=[p['profiler_path'],'--kernel-trace','--output-format','csv','--output-directory',str(r/(stem+'-profile')),'--']+argv
 return argv,env

def command_record(r,index,p):
 argv,env=case_arguments(r,index,p);s=p['case_specs'][index]
 return dict(argv=argv,env_delta={k:v for k,v in env.items()if k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))or k in ['LC_ALL','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']},candidate=s['candidate'],same_binary=True,profiled=s['profiled'],predeclared_process_warmup=s['warmup'],performance_assessed=s['measured'],quality_assessed=False,MTP_optimization_paused=True)

def prepare_images(r,index,p):
 spec=p['case_specs'][index];image=r/(str(index)+'-'+spec['name']+'-images');image.mkdir()
 sources=p['loaded_image_sources_by_arm']['ON'if spec['candidate']else'OFF']
 for role,source in sources.items():shutil.copyfile(r/('expected-'+source+'.hsaco'),image/('expected-'+role+'.hsaco'))
 return image

def main():
 r=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((r/'plan.json').read_text());spec=p['case_specs'][index];stem=str(index)+'-'+spec['name'];prepare_images(r,index,p)
 argv,env=case_arguments(r,index,p);(r/(stem+'-command.json')).write_text(json.dumps(command_record(r,index,p),indent=2)+'\n')
 started=time.monotonic();model_code=None;code=1;error=None;gate=None;timed_out=False
 try:
  with(r/(stem+'.log')).open('xb')as out:model_code=subprocess.run(argv,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=p['case_seconds'][spec['name']]-10).returncode
  code=model_code
  if code==0:
   masked=dict(env,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1');subprocess.run([sys.executable,'-B',str(r/'storage-inspect.py'),str(r),stem],env=masked,check=True,timeout=30)
   subprocess.run([sys.executable,'-B',str(r/'hc-inventory.py'),str(r),stem],env=masked,check=True,timeout=30)
   (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None))+'\n')
   s=importlib.util.spec_from_file_location('frozen_review',r/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
   proof=m.profile_check(r,index,p)if spec['profiled']else m.check_case(r,index,p)
   (r/(stem+'-case-review.json')).write_text(json.dumps(proof,indent=2)+'\n');gate=0
 except subprocess.TimeoutExpired as exc:code=124;timed_out=True;error=repr(exc)
 except BaseException as exc:code=1;gate=1 if model_code==0 else None;error=repr(exc)
 (r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=code,model_exit_code=model_code,model_timed_out=timed_out,error=error,independent_case_review_exit=gate,elapsed_s=time.monotonic()-started))+'\n')
 return code
if __name__=='__main__':raise SystemExit(main())
