#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded profile of the accepted Q2 binary; fresh original Spark GPU lease."""
import fcntl, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path

ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
RUN='qwen38-ds4-corrected-profile2048-20261013-r1'
STAGE=ROOT/'staging'/RUN
CAP=ROOT/'capsules/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
BUILD=ROOT/'builds/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
CONTROL_BUILD=ROOT/'builds/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
OUT=ROOT/'evidence'/RUN
LEASE=ROOT/'coordination/gpu.lock'
MODEL=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def stat():
    s=MODEL.stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

OUT.mkdir(parents=True,exist_ok=False)
record={'run_id':RUN,'owner':'Codex LIE Spark Q2','started_ns':time.time_ns(),
        'exit_code':125,'model_payload_hash_performed':False,
        'foreign_process_termination':False,'future_grant':False}
fd=None
try:
    if len(sys.argv)!=2 or sha(STAGE/'plan.json')!=sys.argv[1]:
        raise RuntimeError('Frozen plan mismatch')
    plan=json.loads((STAGE/'plan.json').read_text())
    for name in ('window.py','postflight.py','benchmark.sh','prompt-2048.ids','prior-postflight.json'):
        if sha(STAGE/name)!=plan['inputs'][name]:
            raise RuntimeError('Frozen input changed: '+name)
    if os.uname().machine!='aarch64' or os.environ.get('SSH_CONNECTION','').split()[2]!='192.168.5.158':
        raise RuntimeError('Not dedicated .158')
    if stat()!=plan['model_stat']:
        raise RuntimeError('Original GGUF metadata changed')
    prior=json.loads((STAGE/'prior-postflight.json').read_text())
    if not prior['release_confirmed'] or len(prior['scans'])!=2:
        raise RuntimeError('Previous independent closure missing')
    if sha(CONTROL_BUILD/'synapse-lie-bench')!=plan['control_binary_sha256']:
        raise RuntimeError('Control binary changed')
    if sha(BUILD/'synapse-lie-bench')!=plan['binary_sha256']:
        raise RuntimeError('Accepted binary changed')
    for name in ('spark-run.py','spark-container.py'):
        if sha(CAP/'tools'/name)!=plan['inputs'][name]:
            raise RuntimeError('Container helper changed: '+name)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if boot!=plan['boot_id']:raise RuntimeError('Boot changed')
    o=mod('spark_observer',CAP/'tools/spark-run.py')
    c=mod('spark_container',CAP/'tools/spark-container.py')
    if o.reference_processes():raise RuntimeError('Reference engine active')
    apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    if apps:raise RuntimeError('Other GPU compute client present')
    gpu=o.query(['nvidia-smi','--query-gpu=uuid,temperature.gpu,utilization.gpu',
                 '--format=csv,noheader,nounits']).strip()
    if not gpu.startswith(plan['gpu_uuid']+','):
        raise RuntimeError('GPU identity changed')
    fd=os.open(LEASE,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=o.check_lease(fd,LEASE)
    if [lease['device'],lease['inode']]!=plan['lease_dev_inode']:
        raise RuntimeError('Original lease identity changed')
    record['admission']={'boot_id':boot,'gpu':gpu,'model_stat':stat(),'lease':lease,
                         'binary_sha256':plan['binary_sha256']}
    (OUT/'admission.json').write_text(json.dumps(record['admission'],indent=2)+'\n')
    for name in ('plan.json','benchmark.sh','prompt-2048.ids'):
        (OUT/name).write_bytes((STAGE/name).read_bytes())
    job=OUT/'model-window';job.mkdir()
    code=c.run(ROOT,CAP,job,['bash','/evidence/benchmark.sh'],mounts=[
        (str(CAP),'/src',False),(str(BUILD),'/build',False),
        (str(CONTROL_BUILD),'/control',False),
        (str(MODEL.parent),'/model',False),(str(OUT),'/evidence',True)],
        env={'LC_ALL':'C','HF_HUB_OFFLINE':'1'},gpu=True,budget_mib=110000,
        timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
    record['model_exit']=code
    if code:raise RuntimeError('Profile command exited '+str(code))
    for name in ('candidate-all-features-2k.jsonl','candidate.sqlite','candidate.nsys-rep'):
        p=OUT/name;record.setdefault('outputs',{})[name]={'bytes':p.stat().st_size,'sha256':sha(p)}
    if stat()!=plan['model_stat']:raise RuntimeError('GGUF metadata changed during run')
    scans=[]
    for _ in range(2):
        apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        refs=o.reference_processes()
        scans.append({'time_ns':time.time_ns(),'compute_clients':apps,'reference':refs})
        if apps or refs:raise RuntimeError('GPU compute still active')
        time.sleep(1)
    record['closure_scans']=scans;record['exit_code']=0
except BaseException as ex:
    record['error']={'type':type(ex).__name__,'message':str(ex)}
finally:
    if fd is not None:
        try:record['lease_before_release']=o.check_lease(fd,LEASE)
        except BaseException as ex:record.setdefault('cleanup_errors',[]).append(str(ex))
        os.close(fd)
    record['model_after']=stat();record['ended_ns']=time.time_ns()
    (OUT/'window-result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
sys.exit(record['exit_code'])
