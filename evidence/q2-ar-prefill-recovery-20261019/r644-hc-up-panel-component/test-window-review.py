# SPDX-License-Identifier: MIT
"""CPU envelope refusals; the inner array reader is explicitly mocked here."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('panel_window_CPU',R/'tools/qualification/review-hc-up-panel-window.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=json.loads((H/'method-draft.json').read_bytes());refusals=[]
def reject(label,call):
    try:call()
    except (AssertionError,KeyError,ValueError,TypeError,OSError,EOFError):refusals.append(label)
    else:raise AssertionError('Invalid window frame accepted: '+label)
q=dict(passed=True,model_inference=False,quality_assessed=False,model_performance_claim=False,
    raw_pack_alignments=8,raw_pack_original_elements=26214400,numerical_records=35,
    full_array_pairs=121,original_panel_permutations=43,FP64_witnesses=560,
    changed_input_graph_replays=6,graphs=38,timing_pairs=48,measured_pairs=36,performance=[{}]*6)
m.array_review=lambda _root:copy.deepcopy(q)
with tempfile.TemporaryDirectory(prefix='CPU-window-envelope-',dir=H) as temporary:
    root=Path(temporary)
    for name,path in p['local_inputs'].items():shutil.copyfile(R/path,root/name)
    (root/'plan.json').write_bytes((H/'method-draft.json').read_bytes());want=sha(root/'plan.json')
    s=p['component_specs'][0];child=root/s['directory'];child.mkdir();(child/'loaded-images').mkdir()
    shutil.copyfile(root/s['plan_file'],child/'plan.json')
    for dest,source in s['copies'].items():shutil.copyfile(root/source,child/dest)
    (child/'arrays.bin.gz').write_bytes(b'CPU-envelope-only: no numerical array claim')
    ex=dict(actual_exit_code=0,timed_out=False,argv=p['fixture_argv'])
    (child/'fixture-exit.json').write_text(json.dumps(ex))
    images=child/'loaded-images';targets=[]
    for role in ('parent','candidate','carry'):
        pin=p['loaded_images'][role]
        shutil.copyfile(images/('expected-'+role+'.hsaco'),images/('loaded-'+role+'-storage.hsaco'))
        targets.append(dict(name=role,expected_prefix_bytes=pin['bytes'],loaded_storage_bytes=pin['bytes']))
    capture=dict(passed=True,targets=targets);(images/'loaded-codeobjects.json').write_text(json.dumps(capture))
    result=m.check(root,want);assert result['passed'] and result['all_three_complete_loaded_images_exact']
    reject('wrong-plan-SHA',lambda:m.check(root,'0'*64))
    for key,value in [('actual_exit_code',7),('actual_exit_code',False),('timed_out',True),('argv',['wrong'])]:
        bad=dict(ex);bad[key]=value;(child/'fixture-exit.json').write_text(json.dumps(bad))
        reject('child-'+key+'-'+str(value),lambda:m.check(root,want))
    (child/'fixture-exit.json').write_text(json.dumps(ex))
    for key in list(q):
        saved=q[key];q[key]=None
        reject('array-receipt-'+key,lambda:m.check(root,want));q[key]=saved
    for role in p['loaded_images']:
        file=images/('loaded-'+role+'-storage.hsaco');raw=file.read_bytes()
        for label,bad in [('changed',bytes([raw[0]^1])+raw[1:]),('truncated',raw[:-1]),('extra',raw+b'\0')]:
            file.write_bytes(bad);reject('loaded-'+role+'-'+label,lambda:m.check(root,want));file.write_bytes(raw)
    for label,mutate in [('failed',lambda x:x.update(passed=False)),('missing',lambda x:x['targets'].pop()),
        ('order',lambda x:x['targets'].reverse()),('size',lambda x:x['targets'][0].update(loaded_storage_bytes=0))]:
        bad=copy.deepcopy(capture);mutate(bad);(images/'loaded-codeobjects.json').write_text(json.dumps(bad))
        reject('capture-'+label,lambda:m.check(root,want))
    (images/'loaded-codeobjects.json').write_text(json.dumps(capture))
    file=child/'review-hc-up-panel.py';raw=file.read_bytes();file.write_bytes(raw+b'\n')
    reject('changed-inner-reader',lambda:m.check(root,want));file.write_bytes(raw)
out=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,inner_array_reader_mocked=True,
    actual_GPU_or_module_capture_claimed=False,invalid_controls=len(refusals),refusals=refusals,
    source_sha256={'tools/qualification/review-hc-up-panel-window.py':sha(R/'tools/qualification/review-hc-up-panel-window.py'),
        str(Path(__file__).relative_to(R)):sha(__file__)})
(H/'window-review-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
