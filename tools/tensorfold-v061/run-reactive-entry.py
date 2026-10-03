# SPDX-License-Identifier: MIT
"""Qualify C demand at original numerical dispatch, then compare resident arms."""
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
p.add_argument('--entry-capsule', default='f5831a6e60a3dcca')
p.add_argument('--cpu-attempt', default='reactive-adapter-r1')
p.add_argument('--followup', action='store_true', help='Focused full-ID C1/8K/64K control after error-path changes')
a = p.parse_args()
for name in (a.capsule, a.attempt, a.entry_capsule, a.cpu_attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.', '..'):
        p.error('Expected a single owned directory name')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CONTROL = ROOT/'capsules'/a.capsule
CAP = ROOT/'capsules'/a.entry_capsule
OLD = ROOT/'capsules/297a3bccbb062d82'
BASE = ROOT/'capsules/801f56ba21ff5eba'
PREVIOUS = ROOT/'evidence/tensorfold-v061-c-entry-r3'
CPU = ROOT/'evidence'/a.cpu_attempt
BUILD = ROOT/'builds'/a.cpu_attempt
OLD_BUILD = ROOT/'builds/tensorfold-v061-c-entry-r3'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
OUT = ROOT/'evidence'/a.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


o = module('reactive_entry_observer', CONTROL/'tools/spark-run.py')
r = module('reactive_entry_runner', CONTROL/'tools/spark-container.py')
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR|os.O_NOFOLLOW)
record = {'started_ns':time.time_ns(), 'supervisor':o.identity(os.getpid()),
          'capsule':str(CONTROL), 'reactive_capsule':str(CAP), 'control_capsule':str(OLD),
          'numerical_capsule':str(BASE), 'exit_code':125, 'errors':[], 'arms':[],
          'scope':'C17 demand gates complete original numerical rounds; whole-batch selection; matched full-ID witnesses and CPU metadata separate from GPU evidence'}
before = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode']) != (66306,35395086):
        raise RuntimeError('Lease identity changed')
    for source in (CONTROL,CAP,OLD,BASE):
        manifest = json.loads((source/'source-manifest.json').read_text())
        for name,digest in manifest.items():
            if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Source capsule changed: '+name)
        record.setdefault('source_files_verified',{})[str(source)] = len(manifest)
    cpu = json.loads((CPU/'result.json').read_text())
    if cpu['exit_code'] or cpu['capsule'] != str(CAP) or len(cpu['arms']) != 3 or any(v['exit_code'] for v in cpu['arms']):
        raise RuntimeError('Native reactive CPU qualification is incomplete')
    record['binary_sha256'] = hashlib.sha256((BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest()
    record['bridge_sha256'] = hashlib.sha256((BUILD/'release/liblie_round_bridge.so').read_bytes()).hexdigest()
    expected_binary=cpu.get('binary_sha256')
    expected_bridge=cpu.get('bridge_sha256')
    if CAP.name=='f5831a6e60a3dcca':
        expected_binary='cf0c0cc390f2ff8920dc11a5313e5115a67976e4b09e753754a1d52ca5df44c8'
        expected_bridge='6e5140238a182d39718dd991265b9dfeb7decb7f546fadd883ed2da798dbeadd'
    if record['binary_sha256'] != expected_binary or record['bridge_sha256'] != expected_bridge:
        raise RuntimeError('Qualified reactive executable or bridge changed')
    for stage in ('cpu','gpu'):
        if json.loads((PREVIOUS/(stage+'-result.json')).read_text())['exit_code']:
            raise RuntimeError('Complete original matched campaign is incomplete')
    previous_cpu = json.loads((PREVIOUS/'cpu-result.json').read_text())
    record['control_binary_sha256'] = hashlib.sha256((OLD_BUILD/'release/synapse-lie-bench').read_bytes()).hexdigest()
    if record['control_binary_sha256'] != previous_cpu['binary_sha256']:
        raise RuntimeError('Qualified original C executable changed')
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    save('reference-before.json',before)
    reference = json.loads((OLD/'qualification/reference.json').read_text())
    physical = json.loads((PREVIOUS/'physical-inputs.json').read_text())
    inputs = OUT/'inputs';inputs.mkdir()
    for name,metadata in physical['inputs'].items():
        data = (PREVIOUS/'inputs'/(name+'.tokens')).read_bytes()
        if hashlib.sha256(data).hexdigest() != metadata['file_sha256']:
            raise RuntimeError('Qualified physical input changed: '+name)
        (inputs/(name+'.tokens')).write_bytes(data)
    save('physical-inputs.json',physical)
    witnesses = reference['workloads']
    # Preserve three full repeats at every original PP point. Occupied-context
    # decode stays a separate workload with the full 2048-token output budget.
    main = [c for c in witnesses if c['warmup'] or
            (c['original_stage'] in ('decode-prose','decode-code') and c['original_trial'] < 3) or
            c['original_stage'] == 'prefill' or
            (c['original_stage'] == 'occupied-context-long-output' and c['expected'][0]['prompt_tokens'] in (8192,65536))]
    if len(main) != 37:
        raise RuntimeError('Unexpected matched workload geometry')
    if a.followup:
        prior=ROOT/'evidence/reactive-entry-r2'
        if json.loads((prior/'result.json').read_text())['exit_code']:
            raise RuntimeError('Full matched reactive campaign is incomplete')
        main=[c for c in main if c['warmup'] or
              (c['original_stage'] in ('decode-prose','decode-code') and c['clients']==1) or
              c['label'] in ('prefill_8192_t0','prefill_65536_t0','context_65536_t0')]
        if len(main)!=10:raise RuntimeError('Unexpected follow-up geometry')
        record['scope']='Focused complete original-weight C1/8K/64K full-ID control after adapter error retirement and help changes; prior matched performance remains separate'
    # Demand is withheld before admission, not by truncating a speculative
    # window. The short greedy control is a prefix witness, not a full run.
    demand = []
    for label in ('warmup','sky_c1_t0','code_c4_t0','prefill_8192_t0'):
        c = next(v for v in witnesses if v['label'] == label)
        count = 16 if c['original_stage'] == 'prefill' else 32
        demand.append(dict(c,count=count,idle_ms=20000,
                           expected=[dict(v,token_ids=v['token_ids'][:count]) for v in c['expected']]))
    def plan(name,cases):
        save(name+'-reference.json',dict(reference,workloads=cases))
        rows = ['\t'.join(map(str,[c['label'],inputs/(c['input']+'.tokens'),c['count'],c['clients'],
                                c['temperature'],c['seed'],int(c['warmup']),c['idle_ms']])) for c in cases]
        path = OUT/(name+'-plan.tsv');path.write_text('\n'.join(rows)+'\n');return path
    plans = {'main':plan('main',main),'demand':plan('demand',demand)}
    mounts = [(str(source),str(source),False) for source in dict.fromkeys((CONTROL,CAP,OLD,BASE,BUILD,OLD_BUILD,MODEL.parents[1]))]
    mounts += [(str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)]
    env = {'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1',
           'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
           'PYTHONPATH':str(BASE/'third_party/tensorfold-v061-path/src'),
           'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}
    env.update(json.loads((CAP/'adapters/tensorfold/profile-v061.json').read_text())['environment'])
    arms = [
            ('zero-demand',demand,CAP,BUILD,0,250),
            ('partial-demand',demand,CAP,BUILD,1,0),
            ('reactive',main,CAP,BUILD,8,0),
            ('control',main,OLD,OLD_BUILD,None,0)]
    if a.followup:arms=[arms[2]]
    for name,cases,entry_root,build,credit,hold in arms:
        proof = OUT/name;proof.mkdir()
        argv = [str(build/'release/synapse-lie-bench'),'--root',str(entry_root),'--source-root',str(BASE),
                '--model',str(MODEL),'--engine-version','v0.6.1','--vision','on','--context','262144',
                '--slots','5','--depth','6','--drafts','on','--workload-plan',str(plans['main' if cases is main else 'demand']),
                '--top-k','20','--top-p','.95','--output',str(OUT/(name+'.jsonl'))]
        if credit is not None:
            argv += ['--reactive-library',str(BUILD/'release/liblie_round_bridge.so'),
                     '--reactive-credit',str(credit),'--reactive-hold-ms',str(hold)]
        code = r.run(ROOT,CONTROL,proof,argv,mounts=mounts,env=env,gpu=True,budget_mib=112640,
                     timeout=5400,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'].append({'name':name,'exit_code':code});save('result.json',record)
        if code:
            raise RuntimeError('Original-weight reactive qualification failed: '+name)
        events = [json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]
        if events[-1] != {'event':'complete','exit_code':0} or len(events) != 2*len(cases)+2:
            raise RuntimeError('Incomplete numerical arm: '+name)
        exact = 0
        for index,c in enumerate(cases):
            begin,event = events[2*index+1:2*index+3]
            if begin.get('event') != 'trial_begin' or begin['workload'] != c['label'] or event.get('event') != 'trial' or len(event['requests']) != c['clients']:
                raise RuntimeError('Workload identity differs')
            for row,expected in zip(event['requests'],c['expected']):
                if row['ids'] != expected['token_ids']:
                    raise RuntimeError('Baseline token witness differs: '+name+'/'+c['label'])
                if c['original_stage'] in ('prefill','occupied-context-long-output') and row['upstream_stats']['cached']:
                    raise RuntimeError('Fresh physical context reused prefix state')
                if credit is not None:
                    state = row['reactive_core']
                    if state['staged_tokens'] or state['in_flight'] or state['confirmed_tokens'] != row['outputs'] or state['published_tokens'] != row['outputs']:
                        raise RuntimeError('Reactive output or device span did not retire')
                    if credit == 0 and state['pregrant_dispatches'] != 0:
                        raise RuntimeError('Numerical work dispatched without demand')
                exact += 1
        record['arms'][-1].update(exact_witnesses=exact,groups=len(cases),full_or_prefix='prefix' if cases is demand else 'full')
        save('result.json',record)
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
