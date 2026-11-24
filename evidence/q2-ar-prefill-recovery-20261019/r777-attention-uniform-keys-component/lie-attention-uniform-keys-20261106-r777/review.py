# SPDX-License-Identifier: MIT
"""Frozen exact-output attention/operator review; no model-quality claim."""
import hashlib
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def loaded(case,images):
    report=json.loads((case/'loaded-codeobjects.json').read_bytes())
    assert report['passed']is True and type(report['memory_objects_observed'])is int and report['memory_objects_observed']>=2
    assert len(report['targets'])==2 and {x['name']for x in report['targets']}=={'parent','candidate'}
    assert set(images)=={'parent','candidate'}
    result={}
    for role,want in images.items():
        expected=case/('expected-'+role+'.hsaco');actual=case/('loaded-'+role+'-storage.hsaco')
        entry=next(x for x in report['targets']if x['name']==role)
        raw=expected.read_bytes();body=actual.read_bytes()
        assert len(raw)==want['bytes']==entry['expected_prefix_bytes'] and sha(expected)==want['sha256']
        assert len(raw)<=len(body)==entry['loaded_storage_bytes']<=64*1024*1024 and body[:len(raw)]==raw
        result[role]=dict(expected_sha256=want['sha256'],expected_bytes=len(raw),loaded_sha256=sha(actual),loaded_storage_bytes=len(body))
    assert images['parent']['sha256']!=images['candidate']['sha256']
    return result

def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.attention-uniform-keys-window.v1'and p['cases']==['numerical']and p['model_inference']is False
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    case=root/'numerical';raw=(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
    assert (case/'plan.json').read_bytes()==raw and hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
    for name,digest in p['child_plans']['numerical']['mask_sha256'].items():assert sha(case/name)==digest,name
    ex=json.loads((case/'fixture-exit.json').read_bytes())
    assert ex['actual_exit_code']==0 and ex['timed_out']is False
    spec=importlib.util.spec_from_file_location('attention_arrays',root/'review-attention-query-group.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    sys.path.insert(0,str(root))
    from attention_chunk2048_cases import extended_specs
    expected=extended_specs(m.specs())
    arrays=m.check_archive(case/'arrays.bin',expected,exact_pair=True,candidate_queries=4)
    log=m.check_log(case/'fixture.stdout.jsonl',expected,wave_staging=True,candidate_stem='WmmaTaggedUniformKeysKernel',complete_chunk=True)
    assert arrays['passed'] and arrays['complete_array_records']==29 and arrays['complete_elements_checked']==176615424
    assert log['passed'] and log['numeric_records']==29 and log['timing_samples']==96 and log['changed_input_graph_replays']==9
    assert (case/'arrays.bin').stat().st_size==p['array_archive_uncompressed_bytes']
    numeric=[json.loads(line)for line in (case/'fixture.stdout.jsonl').read_text().splitlines()if json.loads(line).get('event')=='numeric']
    for pair,record in zip(arrays['records'],numeric,strict=True):
        assert pair['index']==record['index'] and pair['pair_max_abs']==record['pair_max_abs']
        assert all(math.isclose(pair[k],record[k],rel_tol=1e-9,abs_tol=1e-11)for k in ('parent_FP64_max_abs','candidate_FP64_max_abs'))
    images=loaded(case,p['loaded_images']['numerical'])
    q=dict(passed=True,arrays=arrays,log=log,actual_loaded_images=images,full_output_pairs=29,
        full_output_elements=176615424,model_performance_assessed=False,operator_performance_assessed=True)
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,full_output_pairs=29,
        full_output_elements=176615424,changed_input_graph_replays=9,case_results=dict(numerical=q),
        model_inference=False,model_performance_assessed=False,quality_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
    raise SystemExit(0 if out['passed']else 1)
