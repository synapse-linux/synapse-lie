# SPDX-License-Identifier: MIT
"""One frozen synthetic case; inputs shared by hardlink,arrays remain distinct."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path

def command(root,index,plan):
    if type(index)is not int or index not in range(4) or plan['cases']!=['gather0','gather1','profile0','profile1']:
        raise ValueError('Unknown frozen fixture case')
    case=plan['cases'][index];mode=int(case[-1]);work=root/case
    profile=case.startswith('profile')
    argv=[str(work/'fixture'),'--profile'if profile else'--qualify',str(work/'arrays.bin.gz'),str(mode)]
    if profile:
        argv=[plan['profiler_path'],'--kernel-trace','--output-format','csv',
            '--output-directory',str(work/'trace'),'--']+argv
    env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))}
    env.update(LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        LIE_DIAG_CODEOBJECT_DIRECTORY=str(work/'loaded-images'))
    return work,argv,env

def main():
    root=Path(sys.argv[1]);index=int(sys.argv[2]);p=json.loads((root/'plan.json').read_text())
    work,argv,env=command(root,index,p);work.mkdir(mode=0o700)
    for name in ['plan.json',*p['staged_sha256']]:
        os.link(root/name,work/name,follow_symlinks=False)
    image=work/'loaded-images';image.mkdir()
    for role in ['parent','candidate','carry']:
        shutil.copyfile(work/('expected-'+role+'.hsaco'),image/('expected-'+role+'.hsaco'))
    (work/'command.json').write_text(json.dumps(dict(argv=argv,gather_mode=int(work.name[-1]),
        profiled=work.name.startswith('profile'),model_inference=False),indent=2)+'\n')
    start=time.monotonic();code=1;error=None
    try:
        with(work/'fixture.jsonl').open('xb')as out,(work/'fixture.stderr').open('xb')as err:
            code=subprocess.run(argv,env=env,stdout=out,stderr=err,timeout=p['case_seconds'][work.name]-10).returncode
    except subprocess.TimeoutExpired as exc:code=124;error=repr(exc)
    except BaseException as exc:code=1;error=repr(exc)
    (work/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=code,error=error,elapsed_s=time.monotonic()-start))+'\n')
    return code

if __name__=='__main__':raise SystemExit(main())
