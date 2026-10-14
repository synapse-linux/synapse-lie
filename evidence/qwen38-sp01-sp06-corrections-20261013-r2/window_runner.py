#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One owned SP01-SP06 integrated full-feature window under the original lease."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
RUN='qwen38-sp01-sp06-corrections-20261013-r2'
CAP=ROOT/'capsules/07176e926af5625f'
OUT=ROOT/'evidence'/RUN
STAGE=ROOT/'staging'/RUN
BUILD=ROOT/'builds/qwen38-sp01-sp06-corrections-20261013-r1'
LEASE=ROOT/'coordination/gpu.lock'
MODEL=Path('/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')

def model_stat():
    s=MODEL.stat()
    return {'dev':s.st_dev,'inode':s.st_ino,'size':s.st_size,
            'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns}

OUT.mkdir(parents=True,exist_ok=False)
assert BUILD.is_dir()
record={'run_id':RUN,'owner':'Codex LIE Spark session','started_ns':time.time_ns(),
        'exit_code':125,'model_payload_hash_performed':False,
        'foreign_process_termination':False,'future_grant':False}
fd=None
try:
    if len(sys.argv)!=2 or sha(STAGE/'plan.json')!=sys.argv[1]:
        raise RuntimeError('frozen plan identity mismatch')
    plan=json.loads((STAGE/'plan.json').read_text())
    if os.uname().machine!='aarch64' or os.environ.get('SSH_CONNECTION','').split()[2]!='192.168.5.158':
        raise RuntimeError('not dedicated .158 SSH host')
    if sha(STAGE/'source-manifest.json')!=plan['source_manifest_sha256'] or \
       sha(STAGE/'benchmark.sh')!=plan['benchmark_sha256'] or \
       sha(STAGE/'prompt-8192.ids')!=plan['input_sha256']:
        raise RuntimeError('staged input hash mismatch')
    manifest=json.loads((STAGE/'source-manifest.json').read_text())
    for item in manifest['files']:
        p=CAP/item['path']
        if not p.is_file() or p.stat().st_size!=item['size'] or sha(p)!=item['sha256']:
            raise RuntimeError('source mismatch: '+item['path'])
    record['source_files_verified']=len(manifest['files'])
    o=module('spark_observer',CAP/'tools/spark-run.py')
    c=module('spark_container',CAP/'tools/spark-container.py')
    previous=ROOT/'evidence/qwen38-sp01-sp06-integrated-20261013-r1'
    old=[json.loads((previous/name/'result.json').read_text())
         for name in ('build-window','operator-window','resource-window','baseline-window','candidate-window')]
    old.append(json.loads((ROOT/'evidence/qwen38-sp06-fixed-route-profile-20261013-r1/profile-window/result.json').read_text()))
    if any(not item['container_removed'] or item['exit_code']!=0 for item in old):
        raise RuntimeError('previous SP06 closure incomplete')
    baseline_build=ROOT/'builds/qwen38-sp01-sp06-integrated-20261013-r1'
    if sha(baseline_build/'synapse-lie-bench')!=plan['baseline_binary_sha256']:
        raise RuntimeError('retained SP06 baseline binary changed')
    failed=json.loads((ROOT/'evidence/qwen38-sp01-sp06-corrections-20261013-r1/build-window/result.json').read_text())
    if not failed['container_removed'] or failed['exit_code']!=1:raise RuntimeError('R1 build closure mismatch')
    old.append(failed)
    prior_scans=[]
    for _ in range(2):
        live=[p for item in old for p in item['owned_processes'] if
              (now:=o.identity(p['pid'])) and now['start_ticks']==p['start_ticks']]
        container_exists=[item['container'] for item in old if
            subprocess.run(['docker','inspect',item['container']],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0]
        prior_scans.append({'time_ns':time.time_ns(),'owned_live':live,
                            'container_exists':container_exists})
        if live or container_exists:
            raise RuntimeError('previous failed build still owns processes or container')
        time.sleep(1)
    record['previous_closure_scans']=prior_scans
    boot=o.query(['cat','/proc/sys/kernel/random/boot_id']).strip()
    if boot!=plan['boot_id']:
        raise RuntimeError('Spark boot identity changed')
    record['model_before']=model_stat()
    ms=record['model_before']
    if (ms['dev'],ms['inode'],ms['size'],ms['mtime_ns']//10**9)!=(66306,34742053,147207127040,1789830972):
        raise RuntimeError('model identity changed')
    if o.reference_processes():
        raise RuntimeError('TensorFold reference is active')
    apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    if apps:
        raise RuntimeError('unadmitted GPU client present')
    gpu=o.query(['nvidia-smi','--query-gpu=uuid,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits']).strip()
    if not gpu.startswith('GPU-3c776c03-84d7-ca7e-5851-643dbf837f3c,'):
        raise RuntimeError('GPU identity changed')
    fd=os.open(LEASE,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lease=o.check_lease(fd,LEASE)
    if (lease['device'],lease['inode'])!=(66306,35395086):
        raise RuntimeError('original lease identity changed')
    record['admission']={'boot_id':boot,'gpu':gpu,'lease':lease,
                         'compute_clients':[],'reference_running':False}
    save('admission.json',record['admission'])
    for name in ('plan.json','benchmark.sh','prompt-8192.ids'):
        (OUT/name).write_bytes((STAGE/name).read_bytes())
    source=(str(CAP),'/src',False)
    build=(str(BUILD),'/build',True)
    evidence=(str(OUT),'/evidence',True)
    thermal='fan-controller-firmware-margin-v1'
    buildout=OUT/'build-window';buildout.mkdir()
    build_cmd=['bash','-lc',
        'cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release '
        '-DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -g" '
        '-DBUILD_TESTING=OFF -DLIE_QWEN4EXP_GPU_TESTS=ON -DLIE_TARGET_PLATFORM=dgx-spark -DLIE_CORE_ONLY=ON '
        '-DLIE_CUDA_KERNELS=ON -DLIE_GUFO_RUNTIME=OFF '
        '-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc '
        '-DCMAKE_CUDA_ARCHITECTURES=121 -DLIE_BUILD_ID='+RUN+' && '
        'cmake --build /build --target test-qwen4exp-q2-grouped synapse-lie-bench -j2']
    code=c.run(ROOT,CAP,buildout,build_cmd,mounts=[source,build],
        env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'-1'},gpu=False,
        budget_mib=8192,timeout=1800,lease_fd=fd,thermal_profile=thermal)
    record['build_exit']=code
    if code!=0:raise RuntimeError('CUDA build exited '+str(code))
    record['binary_sha256']=sha(BUILD/'synapse-lie-bench')
    operator=OUT/'operator-window';operator.mkdir()
    code=c.run(ROOT,CAP,operator,['/build/test-qwen4exp-q2-grouped'],
        mounts=[source,(str(BUILD),'/build',False),evidence],
        env={'LC_ALL':'C'},gpu=True,budget_mib=8192,timeout=300,
        lease_fd=fd,thermal_profile=thermal)
    record['operator_exit']=code
    if code!=0:raise RuntimeError('full expert parity exited '+str(code))
    record['baseline_sha256']=sha(baseline_build/'synapse-lie-bench')
    resource=OUT/'resource-window';resource.mkdir()
    record['resource_exit']=c.run(ROOT,CAP,resource,
        ['bash','-lc','command -v cuobjdump && cuobjdump --dump-resource-usage /build/synapse-lie-bench > /evidence/resource-usage.txt'],
        mounts=[source,(str(BUILD),'/build',False),evidence],
        env={'LC_ALL':'C','CUDA_VISIBLE_DEVICES':'-1'},gpu=False,budget_mib=8192,
        timeout=300,lease_fd=fd,thermal_profile=thermal)
    for arm in ('baseline','candidate'):
        arm_build=baseline_build if arm=='baseline' else BUILD
        model=OUT/(arm+'-window');model.mkdir()
        code=c.run(ROOT,CAP,model,['bash','/evidence/benchmark.sh',arm],
            mounts=[source,(str(arm_build),'/build',False),
                (str(MODEL.parent),'/model',False),evidence],
            env={'LC_ALL':'C','HF_HUB_OFFLINE':'1'},gpu=True,budget_mib=110000,
            timeout=3600,lease_fd=fd,thermal_profile=thermal)
        record[arm+'_exit']=code
        if code!=0:raise RuntimeError(arm+' all-feature model trial exited '+str(code))
    for name in ('baseline-all-features-8k.jsonl','candidate-all-features-8k.jsonl',
                 'operator-window/command.log'):
        p=OUT/name
        record.setdefault('outputs',{})[name]={'bytes':p.stat().st_size,'sha256':sha(p)}
    if model_stat()!=record['model_before']:
        raise RuntimeError('model metadata changed during window')
    scans=[]
    for _ in range(2):
        apps=o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
        ref=o.reference_processes()
        scans.append({'time_ns':time.time_ns(),'compute_clients':apps,'reference':ref})
        if apps or ref:raise RuntimeError('postflight contains a compute client')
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
