# SPDX-License-Identifier: MIT
"""One frozen original-model profile in the keeper's existing owned group."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def arguments(root,index,p):
    spec=p['case_specs'][index];stem=str(index)+'-'+spec['name']
    env={k:v for k,v in os.environ.items()if not k.startswith(
        ('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))}
    for key in ('LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH','HSA_OVERRIDE_GFX_VERSION'):
        env.pop(key,None)
    env.update(p['fixed_environment'])
    env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LIE_QWEN_GDN_WINDOW8='0',
        LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',
        LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_IQ2_NARROW_COMMIT='0',
        LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')),
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1'if spec['candidate']else'0',
        LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='1')
    argv=[str(root/'fixture-model'),'--model',p['model_path'],'--output',str(root/(stem+'.jsonl')),
        '--rope-scaling','yarn2','--prefill-chunk','2048','--users','1','--warmups','0',
        '--ignore-eos','--kv-live-session-cache','off','--suite','corpus-walk-core',
        '--tokens-file',str(root/'tokens.json'),'--ctx-alloc','262273',
        '--ctx-start',str(spec['start']),'--ctx-max',str(spec['maximum']),
        '--step-incr','2048','--gen-tokens',str(spec['tg']),'--repetitions','1',
        '--kv-cache-ram-mb','0','--restore','auto']
    return [p['profiler_path'],'--kernel-trace','--hip-trace','--output-format','csv',
        '--output-directory',str(root/(stem+'-profile')),'--',*argv],env


def record(root,index,p):
    argv,env=arguments(root,index,p)
    return dict(argv=argv,env_delta={k:v for k,v in env.items()if
        k.startswith(('LIE_QWEN_','LIE_CORE_','LIE_BENCH_','LIE_DIAG_'))or
        k in ('LC_ALL','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        same_binary=True,profiled=True,performance_assessed=False,quality_assessed=False,
        candidate=p['case_specs'][index]['candidate'],MTP_optimization_paused=True)


def main(root,index):
    p=json.loads((root/'plan.json').read_bytes());spec=p['case_specs'][index]
    stem=str(index)+'-'+spec['name'];images=root/(stem+'-images');images.mkdir()
    for role,source in spec['loaded_roles'].items():
        shutil.copyfile(root/('expected-'+source+'.hsaco'),images/('expected-'+role+'.hsaco'))
    (root/(stem+'-command.json')).write_text(json.dumps(record(root,index,p),indent=2)+'\n')
    argv,env=arguments(root,index,p);started=time.monotonic();model_code=None;code=1;error=None
    timed_out=False;gate=None
    try:
        with (root/(stem+'.log')).open('xb')as out:
            model_code=subprocess.run(argv,env=env,stdout=out,stderr=subprocess.STDOUT,
                timeout=p['case_seconds'][spec['name']]-20).returncode
        code=model_code
        if not code:
            masked=dict(env,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
            subprocess.run([sys.executable,'-B',str(root/'storage-inspect.py'),str(root),stem],
                env=masked,check=True,timeout=30)
            (root/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,
                model_exit_code=0,model_timed_out=False,error=None))+'\n')
            s=importlib.util.spec_from_file_location('model_case_review',root/'review.py')
            m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
            result=m.case(root,index,p)
            (root/(stem+'-case-review.json')).write_text(json.dumps(result,indent=2)+'\n');gate=0
    except subprocess.TimeoutExpired as exc:code=124;timed_out=True;error=repr(exc)
    except BaseException as exc:code=1;error=repr(exc);gate=1 if model_code==0 else None
    (root/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=code,
        model_exit_code=model_code,model_timed_out=timed_out,error=error,
        independent_case_review_exit=gate,elapsed_s=time.monotonic()-started))+'\n')
    return code


if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1]),int(sys.argv[2])))
