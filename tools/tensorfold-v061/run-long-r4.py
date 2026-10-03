# SPDX-License-Identifier: MIT
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p = argparse.ArgumentParser()
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/a.capsule
BASE = ROOT/'capsules/801f56ba21ff5eba'
OUT = ROOT/'evidence'/('tensorfold-v061-'+a.attempt)
OUT.mkdir(exist_ok=False)
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache'/('tensorfold-v061-'+a.attempt)
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
assert CACHE.is_dir()  # Reuse only this worktree's preceding private compiled artifacts


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


o = module('v061_observer', CAP/'tools/spark-run.py')
r = module('v061_runner', CAP/'tools/spark-container.py')
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR|os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'scope': 'Complete unchanged TensorFold v0.6.1 recipe baseline before conversion',
          'exit_code': 125, 'errors': []}


def save(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2)+'\n')


before = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Lease identity changed')
    m = json.loads((CAP/'source-manifest.json').read_text())
    for n, h in m.items():
        if hashlib.sha256((CAP/n).read_bytes()).hexdigest() != h:
            raise RuntimeError('Source capsule changed: '+n)
    record['source_files_verified'] = len(m)
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must stay stopped')
    save('reference-before.json', before)
    proof = OUT/'baseline';proof.mkdir()
    env = {'LC_ALL':'C', 'API_URL':'http://127.0.0.1:8000', 'PORT':'8000',
           'PYTHONPATH':str(BASE/'third_party/tensorfold-v061-path/src'),
           'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
           'TOKENIZERS_PARALLELISM':'false','TENSORFOLD_PREFILL_ROWS':'2048',
           'TENSORFOLD_MTP_COPY':'1','TENSORFOLD_NO_UPDATE_CHECK':'1',
           'TENSORFOLD_MEMORY_RESERVE_GIB':'2','TENSORFOLD_VISION_WORKSPACE_MIB':'0',
           'TENSORFOLD_IMAGE_TOKENS':'16384','TENSORFOLD_VIDEO_TOKENS':'16384',
           'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),
           'MAX_JOBS':'2'}
    mounts = [(str(CAP),str(CAP),False),(str(BASE),str(BASE),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),
              (str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)]
    argv = ['python3','-B',str(CAP/'qualification/qualify-long-r4.py'),
            '--source',str(BASE),'--model',str(MODEL),'--output',str(OUT)]
    record['baseline_exit_code'] = r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,
                                       budget_mib=112640,timeout=7200,lease_fd=fd,
                                       thermal_profile='fan-controller-firmware-margin-v1')
    if record['baseline_exit_code']:
        raise RuntimeError('Original complete path baseline failed')
    record['exit_code'] = 0
except BaseException as exc:
    record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after = json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
        save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:
            raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key] != after[key]:
                    raise RuntimeError('Reference changed: '+key)
            canonical = lambda xs: sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts']) != canonical(after['Mounts']):
                raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as exc:
        record['errors'].append({'phase':'postflight','type':type(exc).__name__,'message':str(exc)})
        record['exit_code'] = 125
    record['ended_ns'] = time.time_ns()
    save('result.json',record)
    os.close(fd)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
