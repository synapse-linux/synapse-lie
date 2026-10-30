# SPDX-License-Identifier: MIT
"""One bounded selected-build corpus-walk trace; keeper owns the process group."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
def arguments(root,index,p):
    spec=p['case_specs'][index];name=spec['name'];n=spec['depth']
    env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))}
    env.update(p['fixed_environment']);env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(name+'-images')))
    argv=[p['profiler_path'],'--kernel-trace','--output-format','csv','--output-directory',str(root/(name+'-profile')),'--',str(root/'fixture-normal'),
        '--model',p['model_path'],'--output',str(root/(name+'.jsonl')),'--rope-scaling','yarn2','--prefill-chunk','2048','--users','1','--warmups','0',
        '--ignore-eos','--kv-live-session-cache','off','--suite','corpus-walk-core','--tokens-file',str(root/'tokens.json'),'--ctx-alloc','262273',
        '--ctx-start',str(n),'--ctx-max',str(n),'--step-incr','2048','--gen-tokens','128','--repetitions','1','--kv-cache-ram-mb','0','--restore','auto']
    return argv,env
if __name__=='__main__':
    root=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((root/'plan.json').read_bytes());spec=p['case_specs'][index];name=spec['name']
    images=root/(name+'-images');images.mkdir()
    for role in('parent','candidate'):shutil.copyfile(root/'expected-vector.hsaco',images/('expected-'+role+'.hsaco'))
    argv,env=arguments(root,index,p)
    (root/(name+'-command.json')).write_text(json.dumps(dict(argv=argv,env_delta={k:v for k,v in env.items()if k.startswith(('LIE_','OMP_','OPENBLAS_'))or k=='LC_ALL'},profiled=True,performance_assessed=False),indent=2)+'\n')
    started=time.monotonic();code=1;timeout=False;error=None
    try:
        with(root/(name+'.log')).open('xb')as output:code=subprocess.run(argv,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=p['case_seconds'][name]-10).returncode
    except subprocess.TimeoutExpired as e:timeout=True;code=124;error=repr(e)
    except BaseException as e:error=repr(e)
    (root/(name+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=code,timed_out=timeout,error=error,elapsed_s=time.monotonic()-started))+'\n')
    raise SystemExit(code)
