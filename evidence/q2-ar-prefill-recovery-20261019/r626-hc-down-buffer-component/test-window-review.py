# SPDX-License-Identifier: MIT
"""Real outer/inner CPU reader fixture; copied images are NOT GPU captures."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

H=Path(__file__).resolve().parent;R=H.parents[2]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((H/'method-draft.json').read_bytes())
outer=module('hc_buffer_outer_test',R/'tools/qualification/review-hc-down-buffer-window.py')
shared=module('hc_buffer_original_CPU_fixture',R/'tools/qualification/test-hc-down-fixed-surface-review.py')
refused=[]
def reject(label,call):
    try:call()
    except (AssertionError,KeyError,ValueError,TypeError,OSError,EOFError):refused.append(label)
    else:raise AssertionError('Invalid outer evidence accepted: '+label)
with tempfile.TemporaryDirectory(prefix='CPU-window-review-',dir=H) as temporary:
    root=Path(temporary)
    for name,path in p['local_inputs'].items():shutil.copyfile(R/path,root/name)
    (root/'plan.json').write_bytes((H/'method-draft.json').read_bytes());want=sha(root/'plan.json')
    s=p['component_specs'][0];child=root/s['directory'];child.mkdir();(child/'loaded-images').mkdir()
    shutil.copyfile(root/s['plan_file'],child/'plan.json')
    for dest,source in s['copies'].items():shutil.copyfile(root/source,child/dest)
    q=json.loads((child/'plan.json').read_bytes())
    logs=shared.logs_fixture();names=s['function_symbols']
    for row in logs:
        if 'graph_node' in row:
            row['symbol']=names['candidate' if row['arm'] else 'parent']
            if row['arm']==0:row['arguments']=row['arguments'][:3]+[row['arguments'][8]]
    logs.insert(-1,dict(conditioning=True,idle_ms_per_arm=500,graph_replays_per_arm=64,
        complete_calls_per_arm=192,excluded_from_events=True))
    (child/'fixture.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in logs))
    (child/'fixture-exit.json').write_text('{"actual_exit_code":0,"timed_out":false}')
    shared.shared.write_full_fixture(child,[96,97,127,128,1023,1024,2047,2048,2049]+[2048]*6)
    images=child/'loaded-images'
    # Controlled CPU transport fixture. These bytes intentionally simulate
    # loaded-image records to exercise their checker, never establish a load.
    targets=[]
    for role in ('parent','candidate'):
        shutil.copyfile(images/('expected-'+role+'.hsaco'),images/('loaded-'+role+'-storage.hsaco'))
        targets.append(dict(name=role,expected_prefix_bytes=q['loaded_images'][role]['bytes'],
            loaded_storage_bytes=q['loaded_images'][role]['bytes']))
    capture=dict(passed=True,targets=targets)
    (images/'loaded-codeobjects.json').write_text(json.dumps(capture))
    result=outer.check(root,want)
    assert result['passed'] and result['complete_array_pairs']==120 and result['fp64_witnesses']==216
    reject('wrong-plan-sha',lambda:outer.check(root,'0'*64))
    exit_file=child/'fixture-exit.json'
    for bad in (dict(actual_exit_code=7,timed_out=False),dict(actual_exit_code=0,timed_out=True)):
        exit_file.write_text(json.dumps(bad));reject('failed-or-timeout-child',lambda:outer.check(root,want))
    exit_file.write_text('{"actual_exit_code":0,"timed_out":false}')
    for role in ('parent','candidate'):
        loaded=images/('loaded-'+role+'-storage.hsaco');raw=loaded.read_bytes()
        loaded.write_bytes(bytes([raw[0]^1])+raw[1:]);reject('changed-loaded-'+role,lambda:outer.check(root,want));loaded.write_bytes(raw)
    bad=copy.deepcopy(capture);bad['targets'][1]['loaded_storage_bytes']-=1
    (images/'loaded-codeobjects.json').write_text(json.dumps(bad))
    reject('wrong-capture-byte-extent',lambda:outer.check(root,want))
    bad=copy.deepcopy(capture);bad['passed']=False
    (images/'loaded-codeobjects.json').write_text(json.dumps(bad))
    reject('failed-capture',lambda:outer.check(root,want))
    (images/'loaded-codeobjects.json').write_text(json.dumps(capture))
    source=child/'review-hc-down-buffer-base.py';raw=source.read_bytes()
    source.write_bytes(raw+b'\n');reject('changed-inner-reviewer',lambda:outer.check(root,want));source.write_bytes(raw)
out=dict(passed=True,CPU_only=True,GPU_used=False,real_outer_and_inner_reader_exercised=True,
    synthetic_array_pairs=120,synthetic_FP64_witnesses=216,invalid_controls=len(refused),
    refusals=refused,actual_GPU_or_module_capture_claimed=False)
(H/'window-review-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
