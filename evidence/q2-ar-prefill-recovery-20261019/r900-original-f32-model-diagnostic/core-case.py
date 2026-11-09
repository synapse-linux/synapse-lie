# SPDX-License-Identifier: MIT
"""Two original-model core diagnostics; no throughput or task-quality result."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


def memory_sample(group):
    """Only this owned group's current GPU-client fdinfo; no process memory."""
    clients={};processes={}
    for entry in Path('/sys/class/kfd/kfd/proc').iterdir():
        try:
            proc=Path('/proc')/entry.name
            fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
            assert int(fields[2])==group,'Foreign KFD identity appeared'
            status={}
            for line in (proc/'status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:','RssAnon:','RssFile:')):
                    key,value,unit=line.split();assert unit=='kB'
                    status[key[:-1]]=int(value)*1024
            processes[entry.name]=status
            files=list((proc/'fdinfo').iterdir());assert len(files)<=1024
            for path in files:
                text=path.read_text();assert len(text)<=65536
                info=dict(line.split(':',1)for line in text.splitlines()if ':'in line)
                identity=info.get('drm-client-id')
                if identity is None:continue
                identifier=entry.name+'/'+identity.strip();values={}
                for key,value in info.items():
                    match=re.fullmatch(r'\s*([0-9]+) (KiB|MiB|bytes|B)\s*',value)
                    if key.startswith(('drm-memory-','drm-resident-','drm-total-','drm-active-'))and match:
                        values[key]=int(match[1])*{'KiB':1024,'MiB':1024**2,'bytes':1,'B':1}[match[2]]
                old=clients.setdefault(identifier,{})
                for key,value in values.items():old[key]=max(old.get(key,0),value)
        except (FileNotFoundError,ProcessLookupError):
            continue
    return dict(at=time.monotonic(),clients=clients,processes=processes)


def main(root):
    read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=read(root/'plan.json')
    assert sha(root/'plan.json')==read(root/'admission.json')['plan_sha256']
    assert sha(Path(plan['model_client']))==plan['model_client_sha256']
    for name,pin in plan['staged_sha256'].items():assert sha(root/name)==pin,name
    preflight=[]
    for mode in ('ar','mtp'):
        argv=[plan['model_client'],'--suite','core','--build-info']+(['--mtp']if mode=='mtp'else[])
        env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
        with(root/('masked-'+mode+'.stdout')).open('xb')as output,(root/('masked-'+mode+'.stderr')).open('xb')as errors:
            code=subprocess.run(argv,env=env,stdout=output,stderr=errors,timeout=30).returncode
        preflight.append(dict(mode=mode,argv=argv,actual_exit_code=code,GPU_masked=True))
        (root/'masked-preflights.json').write_text(json.dumps(preflight,indent=2)+'\n')
        assert code==0
    for i,spec in enumerate(plan['case_specs']):
        mode=spec['mode'];stem=str(i)+'-'+mode;images=root/(stem+'-images');images.mkdir()
        for role in ('parent','candidate'):shutil.copyfile(root/'expected-small.hsaco',images/('expected-'+role+'.hsaco'))
        env={k:v for k,v in os.environ.items()if not k.startswith(('LIE_','ROCPROF_','HSA_'))}
        for key in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH'):env.pop(key,None)
        delta=dict(plan['fixed_environment'],LIE_DIAG_CODEOBJECT_DIRECTORY=str(images))
        env.update(delta,LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        argv=plan['case_argv'][mode]
        (root/(stem+'-command.json')).write_text(json.dumps(dict(argv=argv,env_delta=delta),indent=2)+'\n')
        status=dict(actual_exit_code=None,timed_out=False,error=None,model_inference=True,
            performance_assessed=False,task_quality_assessed=False)
        observations=[];started=time.monotonic()
        try:
            with(root/(stem+'.log')).open('xb')as log:
                child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
                while child.poll()is None:
                    observations.append(memory_sample(os.getpgrp()))
                    if time.monotonic()-started>plan['per_model_seconds']:
                        status['timed_out']=True;child.terminate();child.wait(timeout=10);break
                    time.sleep(.5)
                status['actual_exit_code']=child.wait(timeout=10)
        except BaseException as error:
            status['error']=repr(error)
        finally:
            status['elapsed_seconds']=time.monotonic()-started
            (root/(stem+'-exit.json')).write_text(json.dumps(status,indent=2)+'\n')
            (root/(stem+'-memory-samples.json')).write_text(json.dumps(observations,indent=2)+'\n')
            totals={};process_peaks={}
            for sample in observations:
                for key in {k for client in sample['clients'].values()for k in client}:
                    totals[key]=max(totals.get(key,0),sum(c.get(key,0)for c in sample['clients'].values()))
                for value in sample['processes'].values():
                    for key,count in value.items():process_peaks[key]=max(process_peaks.get(key,0),count)
            memory=dict(samples=len(observations),foreign_processes_read=0,DRM_fdinfo_available=bool(totals),
                owned_client_sampled_peak_bytes=totals,model_process_status_peaks_bytes=process_peaks,
                sampled_device_peak_is_not_allocator_peak=True,model_inference=True)
            (root/(stem+'-memory.json')).write_text(json.dumps(memory,indent=2)+'\n')
        print(json.dumps(dict(case=i,mode=mode,actual_exit_code=status['actual_exit_code'],timed_out=status['timed_out'],error=status['error'])),flush=True)
        assert status['actual_exit_code']==0 and not status['timed_out']and status['error']is None
        masked=dict(env,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
        with(root/(stem+'-storage.stdout')).open('xb')as output,(root/(stem+'-storage.stderr')).open('xb')as errors:
            code=subprocess.run([sys.executable,'-B',str(root/'storage-inspect.py'),str(root),stem],
                env=masked,stdout=output,stderr=errors,timeout=45).returncode
        assert code==0,'Original source/storage metadata check failed'
    assert sha(Path(plan['model_client']))==plan['model_client_sha256']
    return 0


if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1])))
