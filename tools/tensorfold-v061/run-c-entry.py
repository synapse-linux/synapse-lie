# SPDX-License-Identifier: MIT
"""Qualify the delegated C entry on the dedicated, leased .158 host."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
p.add_argument('--stage', choices=('cpu', 'gpu'), required=True)
a = p.parse_args()
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/a.capsule
BASE = ROOT/'capsules/801f56ba21ff5eba'
OUT = ROOT/'evidence'/('tensorfold-v061-'+a.attempt)
BUILD = ROOT/'builds'/('tensorfold-v061-'+a.attempt)
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
if a.stage == 'cpu':
    OUT.mkdir(exist_ok=False)
    BUILD.mkdir(exist_ok=False)
else:
    assert json.loads((OUT/'cpu-result.json').read_text())['exit_code'] == 0


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def save(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2)+'\n')


o = module('c_entry_observer', CAP/'tools/spark-run.py')
r = module('c_entry_runner', CAP/'tools/spark-container.py')
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR|os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'original_source_capsule': str(BASE), 'stage': a.stage,
          'scope': 'Complete original v0.6.1 engine delegated through C17 and matched direct control; no numerical conversion',
          'exit_code': 125, 'errors': [], 'arms': []}
before = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Lease identity changed')
    for source in (CAP, BASE):
        manifest = json.loads((source/'source-manifest.json').read_text())
        for name, digest in manifest.items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Source capsule changed: '+name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must stay stopped')
    save(a.stage+'-reference-before.json', before)
    mounts = [(str(CAP),str(CAP),False),(str(BASE),str(BASE),False),
              (str(BUILD),str(BUILD),a.stage == 'cpu'),(str(OUT),str(OUT),True)]
    env = {'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1',
           'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
           'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    if a.stage == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        for mode,kind,sanitize in [('debug','Debug','OFF'),('asan','Debug','ON'),('release','Release','OFF')]:
            b = BUILD/mode
            commands = [
                ['cmake','-S',str(CAP),'-B',str(b),'-DLIE_TENSORFOLD_PATH=ON','-DLIE_CORE_ONLY=ON',
                 '-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE='+kind,'-DLIE_SANITIZERS='+sanitize],
                ['cmake','--build',str(b),'--parallel','2','--target','synapse-lie-bench','test-tensorfold-path'],
                ['ctest','--test-dir',str(b),'--output-on-failure','-R','^(tensorfold-path-(owner|cli|metadata)|spark-fan-thermal)-cpu$']]
            body = ('import json,subprocess,sys\ncommands='+repr(commands)+
                    '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
            proof = OUT/('cpu-'+mode);proof.mkdir()
            code = r.run(ROOT,CAP,proof,['python3','-B','-c',body],mounts=mounts,env=env,
                         budget_mib=4096,timeout=1800,lease_fd=fd)
            record['arms'].append({'name':mode,'exit_code':code})
            save('cpu-result.json', record)
            if code:
                raise RuntimeError('Focused native qualification failed: '+mode)
        record['binary_sha256'] = hashlib.sha256((BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest()
    else:
        cpu = json.loads((OUT/'cpu-result.json').read_text())
        if cpu['capsule'] != str(CAP) or hashlib.sha256((BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest() != cpu['binary_sha256']:
            raise RuntimeError('Qualified source or executable changed')
        assert CACHE.is_dir()
        mounts.extend([(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(CACHE),str(CACHE),True)])
        prepare = OUT/'prepare';prepare.mkdir()
        code = r.run(ROOT,CAP,prepare,['python3','-B',str(CAP/'tools/tensorfold-v061/prepare-c-entry.py'),
                     '--source',str(BASE),'--model',str(MODEL),'--reference',str(CAP/'qualification/reference.json'),
                     '--output',str(OUT)],mounts=mounts,env=env,budget_mib=4096,timeout=600,lease_fd=fd)
        record['arms'].append({'name':'prepare-physical-inputs-cpu','exit_code':code})
        if code:
            raise RuntimeError('Physical input preparation failed')
        env.pop('OMP_NUM_THREADS')
        env.pop('OPENBLAS_NUM_THREADS')
        env.update(PYTHONPATH=str(BASE/'third_party/tensorfold-v061-path/src'),
                   TENSORFOLD_PREFILL_ROWS='2048',TENSORFOLD_MTP_COPY='1',TENSORFOLD_NO_UPDATE_CHECK='1',
                   TENSORFOLD_MEMORY_RESERVE_GIB='2',TENSORFOLD_VISION_WORKSPACE_MIB='0',
                   TENSORFOLD_IMAGE_TOKENS='16384',TENSORFOLD_VIDEO_TOKENS='16384',
                   TORCH_EXTENSIONS_DIR=str(CACHE/'torch'),TRITON_CACHE_DIR=str(CACHE/'triton'),MAX_JOBS='2')
        # Keep the original numerical source at its qualified absolute path,
        # reusing only this worktree's private compiler cache.
        for name,entry in [('c17',[str(BUILD/'release/synapse-lie-bench')]),
                           ('python',['python3','-B',str(CAP/'tools/tensorfold-path-bench.py')])]:
            proof = OUT/name;proof.mkdir()
            argv = entry+['--root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),
                          '--engine-version','v0.6.1','--vision','on','--context','262144','--slots','5',
                          '--depth','6','--drafts','on','--workload-plan',str(OUT/'workload-plan.tsv'),
                          '--top-k','20','--top-p','.95','--output',str(OUT/(name+'.jsonl'))]
            code = r.run(ROOT,CAP,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,
                         timeout=7200,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
            record['arms'].append({'name':name,'exit_code':code})
            save('gpu-result.json', record)
            if code:
                raise RuntimeError('Matched delegated model arm failed: '+name)
    record['exit_code'] = 0
except BaseException as exc:
    record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after = json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
        save(a.stage+'-reference-after.json',after)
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
    save(a.stage+'-result.json',record)
    os.close(fd)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
