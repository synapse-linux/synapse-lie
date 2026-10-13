#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Source-bound direct DS4 native decode original-Q2 comparison on dedicated Spark."""
import fcntl, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
RUN='qwen38-spark-q8-source-tile-gpu2048-20261013-r1'
STAGE=ROOT/'staging'/RUN
BASE_CAP=ROOT/'capsules/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
BASE_BUILD=ROOT/'builds/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
CONTROL_BUILD=ROOT/'builds/qwen38-ds4-gdn-convention-gpu2048-20261013-r1'
CAP=ROOT/'capsules'/RUN
BUILD=ROOT/'builds'/RUN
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
    s=MODEL.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

OUT.mkdir(parents=True,exist_ok=False)
rec={'run_id':RUN,'owner':'Codex LIE Spark Q2','started_ns':time.time_ns(),
     'exit_code':125,'model_payload_hash_performed':False,'future_grant':False,
     'foreign_process_termination':False}
fd=None
try:
    if len(sys.argv)!=2 or sha(STAGE/'plan.json')!=sys.argv[1]:
        raise RuntimeError('Frozen plan mismatch')
    plan=json.loads((STAGE/'plan.json').read_text())
    for name,digest in plan['inputs'].items():
        if sha(STAGE/name)!=digest:raise RuntimeError('Input changed: '+name)
    if os.uname().machine!='aarch64' or os.environ.get('SSH_CONNECTION','').split()[2]!='192.168.5.158':
        raise RuntimeError('Not dedicated .158')
    prior=json.loads((STAGE/'prior-postflight.json').read_text())
    if not prior['release_confirmed'] or len(prior['scans'])!=2:
        raise RuntimeError('Previous independent closure missing')
    if stat()!=plan['model_stat'] or Path('/proc/sys/kernel/random/boot_id').read_text().strip()!=plan['boot_id']:
        raise RuntimeError('Boot or GGUF metadata changed')
    if sha(CONTROL_BUILD/'synapse-lie-bench')!=plan['control_binary_sha256']:
        raise RuntimeError('Control binary changed')
    for name,digest in plan['base_files'].items():
        if sha(BASE_CAP/name)!=digest:raise RuntimeError('Base source changed: '+name)
    o=mod('spark_observer',BASE_CAP/'tools/spark-run.py')
    c=mod('spark_container',BASE_CAP/'tools/spark-container.py')
    if o.reference_processes():raise RuntimeError('Reference engine active')
    apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    if apps:raise RuntimeError('Other GPU compute client present')
    gpu=o.query(['nvidia-smi','--query-gpu=uuid,temperature.gpu,utilization.gpu',
                 '--format=csv,noheader,nounits']).strip()
    if not gpu.startswith(plan['gpu_uuid']+','):raise RuntimeError('GPU identity changed')
    fd=os.open(LEASE,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=o.check_lease(fd,LEASE)
    if [lease['device'],lease['inode']]!=plan['lease_dev_inode']:
        raise RuntimeError('Original lease identity changed')
    rec['admission']={'boot_id':plan['boot_id'],'gpu':gpu,'model_stat':stat(),'lease':lease,
                      'control_binary_sha256':plan['control_binary_sha256']}
    (OUT/'admission.json').write_text(json.dumps(rec['admission'],indent=2)+'\n')
    subprocess.run(['cp','-a','--reflink=auto',str(BASE_CAP),str(CAP)],check=True)
    subprocess.run(['cp','-a','--reflink=auto',str(BASE_BUILD),str(BUILD)],check=True)
    for entry,digest in plan['inputs'].items():
        if not entry.startswith('delta/'):continue
        name=entry[6:]
        (CAP/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(STAGE/entry,CAP/name)
        if sha(CAP/name)!=digest:raise RuntimeError('Candidate source copy changed: '+name)
    shutil.copy2(STAGE/'build.sh',CAP/'evidence-build.sh')
    for name in ('benchmark.sh','prompt-2048.ids','numeric.sh'):
        (OUT/name).write_bytes((STAGE/name).read_bytes())
    source=(str(CAP),'/src',False);build=(str(BUILD),'/build',True)
    thermal='fan-controller-firmware-margin-v1'
    window=OUT/'build-window';window.mkdir()
    code=c.run(ROOT,CAP,window,['bash','/src/evidence-build.sh'],
        mounts=[source,build],env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'-1'},
        gpu=False,budget_mib=8192,timeout=1800,lease_fd=fd,thermal_profile=thermal)
    rec['build_exit']=code
    if code:raise RuntimeError('CUDA build exited '+str(code))
    rec['binaries']={name:sha(BUILD/name) for name in
                     ('test-qwen4exp-q8-dense','test-qwen4exp-ds4-q8-decode','synapse-lie-bench')}
    window=OUT/'numeric-window';window.mkdir()
    code=c.run(ROOT,CAP,window,['bash','/evidence/numeric.sh'],mounts=[
        source,(str(BUILD),'/build',False),(str(OUT),'/evidence',True)],
        env={'LC_ALL':'C'},gpu=True,budget_mib=8192,
        timeout=600,lease_fd=fd,thermal_profile=thermal)
    rec['numeric_exit']=code
    if code:raise RuntimeError('Source-tile Q8 numeric fixture exited '+str(code))
    window=OUT/'model-window';window.mkdir()
    code=c.run(ROOT,CAP,window,['bash','/evidence/benchmark.sh'],mounts=[
        source,(str(BUILD),'/build',False),(str(CONTROL_BUILD),'/control',False),
        (str(MODEL.parent),'/model',False),(str(OUT),'/evidence',True)],
        env={'LC_ALL':'C','HF_HUB_OFFLINE':'1'},gpu=True,budget_mib=110000,
        timeout=3600,lease_fd=fd,thermal_profile=thermal)
    rec['model_exit']=code
    if code:raise RuntimeError('Matched original-model arms exited '+str(code))
    rec['outputs']={name:{'bytes':(OUT/name).stat().st_size,'sha256':sha(OUT/name)}
                    for name in ('dense-numeric.jsonl','ds4-packed-numeric.jsonl','control-all-features-2k.jsonl',
                                 'candidate-all-features-2k.jsonl')}
    if stat()!=plan['model_stat']:raise RuntimeError('GGUF metadata changed')
    scans=[]
    for _ in range(2):
        apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        refs=o.reference_processes()
        scans.append({'time_ns':time.time_ns(),'compute_clients':apps,'reference':refs})
        if apps or refs:raise RuntimeError('GPU compute still active')
        time.sleep(1)
    rec['closure_scans']=scans;rec['exit_code']=0
except BaseException as ex:
    rec['error']={'type':type(ex).__name__,'message':str(ex)}
finally:
    if fd is not None:
        try:rec['lease_before_release']=o.check_lease(fd,LEASE)
        except BaseException as ex:rec.setdefault('cleanup_errors',[]).append(str(ex))
        os.close(fd)
    rec['model_after']=stat();rec['ended_ns']=time.time_ns()
    (OUT/'window-result.json').write_text(json.dumps(rec,indent=2)+'\n')
print(json.dumps(rec),flush=True)
sys.exit(rec['exit_code'])
