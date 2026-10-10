# SPDX-License-Identifier: MIT
"""Repeat fresh 8K prefill controls, reversing the matched entry order."""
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
a = p.parse_args()
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CONTROL = ROOT/'capsules'/a.capsule
CAP = ROOT/'capsules/297a3bccbb062d82'
BASE = ROOT/'capsules/801f56ba21ff5eba'
PREVIOUS = ROOT/'evidence/tensorfold-v061-c-entry-r3'
BUILD = ROOT/'builds/tensorfold-v061-c-entry-r3'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
OUT = ROOT/'evidence'/('tensorfold-v061-'+a.attempt)
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


o = module('prefill_repeat_observer', CONTROL/'tools/spark-run.py')
r = module('prefill_repeat_runner', CONTROL/'tools/spark-container.py')
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR|os.O_NOFOLLOW)
record = {'started_ns':time.time_ns(), 'supervisor':o.identity(os.getpid()),
          'capsule':str(CONTROL), 'entry_capsule':str(CAP), 'numerical_capsule':str(BASE),
          'scope':'Fresh 8192-token prompts; original numerical engine and qualified C executable unchanged; reverse Python/C order; OS page cache uncontrolled',
          'exit_code':125, 'errors':[], 'arms':[]}
before = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306,35395086):
        raise RuntimeError('Lease identity changed')
    for source in (CONTROL,CAP,BASE):
        manifest = json.loads((source/'source-manifest.json').read_text())
        for name,digest in manifest.items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Source capsule changed: '+name)
        record.setdefault('source_files_verified',{})[str(source)] = len(manifest)
    for stage in ('cpu','gpu'):
        if json.loads((PREVIOUS/(stage+'-result.json')).read_text())['exit_code']:
            raise RuntimeError('Full matched campaign has not completed')
    cpu = json.loads((PREVIOUS/'cpu-result.json').read_text())
    record['binary_sha256'] = hashlib.sha256((BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest()
    if record['binary_sha256'] != cpu['binary_sha256']:
        raise RuntimeError('Qualified C executable changed')
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must stay stopped')
    save('reference-before.json',before)
    reference = json.loads((CAP/'qualification/reference.json').read_text())
    physical = json.loads((PREVIOUS/'physical-inputs.json').read_text())
    cases = [case for case in reference['workloads'] if case['warmup'] or
             (case['expected'][0]['prompt_tokens'] == 8192 and
              case['original_stage'] in ('prefill','occupied-context-long-output'))]
    if len(cases) != 7:
        raise RuntimeError('Unexpected focused control geometry')
    inputs = OUT/'inputs';inputs.mkdir()
    expected = [];plan = [];digests = []
    for case in cases:
        source = PREVIOUS/'inputs'/(case['input']+'.tokens')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != physical['inputs'][case['input']]['file_sha256']:
            raise RuntimeError('Qualified physical input changed')
        count = case['count'] if case['warmup'] else 16
        path = inputs/source.name;path.write_bytes(data)
        if not case['warmup']:
            digests.append(hashlib.sha256(data).hexdigest())
        selected = dict(case,count=count,idle_ms=30000,
                        expected=[dict(case['expected'][0],token_ids=case['expected'][0]['token_ids'][:count])])
        expected.append(selected)
        plan.append('\t'.join(map(str,[case['label'],str(path),count,1,case['temperature'],case['seed'],int(case['warmup']),30000])))
    if len(set(digests)) != 6:
        raise RuntimeError('Fresh prefill inputs are not distinct')
    save('reference.json',dict(reference,workloads=expected))
    (OUT/'workload-plan.tsv').write_text('\n'.join(plan)+'\n')
    mounts = [(str(source),str(source),False) for source in (CONTROL,CAP,BASE,BUILD,MODEL.parents[1])]
    mounts.extend([(str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)])
    env = {'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1',
           'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
           'PYTHONPATH':str(BASE/'third_party/tensorfold-v061-path/src'),
           'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    env.update(json.loads((CAP/'adapters/tensorfold/profile-v061.json').read_text())['environment'])
    for name,entry in [('python',['python3','-B',str(CAP/'tools/tensorfold-path-bench.py')]),
                       ('c17',[str(BUILD/'release/synapse-lie-bench')])]:
        proof = OUT/name;proof.mkdir()
        argv = entry+['--root',str(CAP),'--source-root',str(BASE),'--model',str(MODEL),
                      '--engine-version','v0.6.1','--vision','on','--context','262144','--slots','5',
                      '--depth','6','--drafts','on','--workload-plan',str(OUT/'workload-plan.tsv'),
                      '--top-k','20','--top-p','.95','--output',str(OUT/(name+'.jsonl'))]
        code = r.run(ROOT,CONTROL,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,
                     timeout=1800,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:
            raise RuntimeError('Focused model control failed: '+name)
        events = [json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]
        if events[-1] != {'event':'complete','exit_code':0} or len(events) != 16:
            raise RuntimeError('Focused control is incomplete')
        for case,event in zip(expected,[v for v in events if v.get('event') == 'trial']):
            row = event['requests'][0]
            if row['ids'] != case['expected'][0]['token_ids']:
                raise RuntimeError('Full baseline token IDs differ: '+case['label'])
            if not case['warmup'] and row['upstream_stats']['cached']:
                raise RuntimeError('Focused prefill reused model prefix state')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after = json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
        save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:
            raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key] != after[key]:raise RuntimeError('Reference changed: '+key)
            canonical = lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts']) != canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)})
        record['exit_code'] = 125
    record['ended_ns'] = time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
