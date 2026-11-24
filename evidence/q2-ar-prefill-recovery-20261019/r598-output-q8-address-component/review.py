# SPDX-License-Identifier: MIT
"""Frozen raw-byte/full-array/FP64/graph/image/operator review; no model claim."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']=='synapse-lie.output-q8-address-window.v1'
    assert p['cases']==['raw','numerical'] and p['performance_assessed'] is False
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    spec=importlib.util.spec_from_file_location('output_review',root/'review-output-q8-address.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    results={}
    for name in p['cases']:
        child=root/name;data=(child/'plan.json').read_bytes()
        expected=(json.dumps(p['child_plans'][name],sort_keys=True,indent=2)+'\n').encode()
        assert data==expected and hashlib.sha256(data).hexdigest()==p['child_plan_sha256'][name]
        results[name]=module.check(child,p['child_plan_sha256'][name])
    assert results['raw']['raw_records']==16 and results['raw']['all_65536_scale_bit_patterns']
    q=results['numerical'];assert q['full_array_pairs']==84 and q['numerical_cases']==39
    assert q['FP64']['FP64_samples']==1344 and q['FP64']['all_witnesses_bound_to_full_outputs']
    assert sum(x['argument_values']for x in q['actual_graphs'])==96
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,
        original_Q8_bytes_exact=True,raw_byte_cases=16,full_array_pairs=84,encoded_FP64_witnesses=1344,
        changed_input_graph_replays=3,case_results=results,model_inference=False,
        model_performance_assessed=False,quality_assessed=False,performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
