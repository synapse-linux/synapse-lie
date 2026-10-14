#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One bounded fixed-route CUDA trace using the frozen SP01-SP06 binary."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules/a27c830f5fdf54b0'
BUILD = ROOT/'builds/qwen38-sp01-sp06-integrated-20261013-r1'
STAGE = ROOT/'staging/qwen38-sp06-fixed-route-profile-20261013-r1'
OUT = ROOT/'evidence/qwen38-sp06-fixed-route-profile-20261013-r1'
PREVIOUS = ROOT/'evidence/qwen38-sp01-sp06-integrated-20261013-r1'
LEASE = ROOT/'coordination/gpu.lock'
MODEL = Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

def model_stat():
    s=MODEL.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')

OUT.mkdir(parents=True,exist_ok=False)
record={'run_id':OUT.name,'owner':'Codex LIE Spark session',
        'started_ns':time.time_ns(),'exit_code':125,'future_grant':False,
        'model_payload_hash_performed':False,'foreign_process_termination':False}
fd=None
try:
    if len(sys.argv)!=2 or sha(STAGE/'plan.json')!=sys.argv[1]:
        raise RuntimeError('frozen plan identity mismatch')
    plan=json.loads((STAGE/'plan.json').read_text())
    if sha(STAGE/'profile.sh')!=plan['profile_sha256']:
        raise RuntimeError('profile command changed')
    if os.uname().machine!='aarch64' or os.environ.get('SSH_CONNECTION','').split()[2]!='192.168.5.158':
        raise RuntimeError('not dedicated .158 SSH host')
    if sha(BUILD/'test-qwen4exp-q2-grouped')!=plan['binary_sha256']:
        raise RuntimeError('qualified fixture binary changed')
    prior=json.loads((PREVIOUS/'window-result.json').read_text())
    audit=json.loads((PREVIOUS/'postflight.json').read_text())
    if prior['exit_code'] or not audit['release_confirmed']:
        raise RuntimeError('integrated predecessor did not close')
    o=module('spark_observer',CAP/'tools/spark-run.py')
    c=module('spark_container',CAP/'tools/spark-container.py')
    owned=[json.loads((PREVIOUS/name/'result.json').read_text()) for name in
           ('build-window','operator-window','resource-window','baseline-window','candidate-window')]
    for _ in range(2):
        live=[p for item in owned for p in item.get('owned_processes',[]) if
              (now:=o.identity(p['pid'])) and now['start_ticks']==p['start_ticks']]
        containers=[item['container'] for item in owned if
                    subprocess.run(['docker','inspect',item['container']],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0]
        if live or containers:raise RuntimeError('predecessor still owns work')
        time.sleep(1)
    boot=o.query(['cat','/proc/sys/kernel/random/boot_id']).strip()
    if boot!=plan['boot_id']:raise RuntimeError('boot identity changed')
    record['model_before']=model_stat()
    if record['model_before']!=(66306,34742053,147207127040,
        1789830972390000000,1789969692273704384):
        raise RuntimeError('original model identity changed')
    if o.reference_processes():raise RuntimeError('reference engine active')
    apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    if apps:raise RuntimeError('unadmitted GPU client')
    gpu=o.query(['nvidia-smi','--query-gpu=uuid,temperature.gpu,utilization.gpu',
                 '--format=csv,noheader,nounits']).strip()
    if not gpu.startswith('GPU-3c776c03-84d7-ca7e-5851-643dbf837f3c,'):
        raise RuntimeError('GPU identity changed')
    fd=os.open(LEASE,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=o.check_lease(fd,LEASE)
    if (lease['device'],lease['inode'])!=(66306,35395086):
        raise RuntimeError('original lease identity changed')
    record['admission']={'boot_id':boot,'gpu':gpu,'lease':lease,'compute_clients':[]}
    save('admission.json',record['admission'])
    (OUT/'plan.json').write_bytes((STAGE/'plan.json').read_bytes())
    (OUT/'profile.sh').write_bytes((STAGE/'profile.sh').read_bytes())
    job=OUT/'profile-window';job.mkdir()
    code=c.run(ROOT,CAP,job,['bash','/evidence/profile.sh'],mounts=[
        (str(CAP),'/src',False),(str(BUILD),'/build',False),
        (str(OUT),'/evidence',True)],env={'LC_ALL':'C'},gpu=True,
        budget_mib=8192,timeout=900,lease_fd=fd,
        thermal_profile='fan-controller-firmware-margin-v1')
    record['profile_exit']=code
    if code:raise RuntimeError('fixed-route CUDA profile exited '+str(code))
    for name in ('fixture.nsys-rep','fixture.sqlite','profile-window/command.log'):
        p=OUT/name
        record.setdefault('outputs',{})[name]={'bytes':p.stat().st_size,'sha256':sha(p)}
    if model_stat()!=record['model_before']:
        raise RuntimeError('model metadata changed')
    scans=[]
    for _ in range(2):
        apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        ref=o.reference_processes()
        scans.append({'time_ns':time.time_ns(),'compute_clients':apps,'reference':ref})
        if apps or ref:raise RuntimeError('postflight compute client remains')
        time.sleep(1)
    record['closure_scans']=scans
    record['exit_code']=0
except BaseException as exc:
    record['error']={'type':type(exc).__name__,'message':str(exc)}
finally:
    if fd is not None:
        try:record['lease_before_release']=o.check_lease(fd,LEASE)
        except BaseException as exc:record.setdefault('cleanup_errors',[]).append(str(exc))
        os.close(fd)
    record['model_after']=model_stat()
    record['ended_ns']=time.time_ns()
    save('window-result.json',record)
print(json.dumps(record),flush=True)
sys.exit(record['exit_code'])
