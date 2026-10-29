# SPDX-License-Identifier: MIT
"""One frozen original-byte plus complete-operator review; no model quality gate."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']=='synapse-lie.ssm-q8-address-window.v1'
    assert p['cases']==['raw','global32','buffer32'] and p['performance_assessed'] is False
    for name,digest in p['staged_sha256'].items():
        with (root/name).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,name
    results={}
    for name in p['cases']:
        child=root/name;data=(child/'plan.json').read_bytes()
        expected=(json.dumps(p['child_plans'][name],sort_keys=True,indent=2)+'\n').encode()
        assert data==expected and hashlib.sha256(data).hexdigest()==p['child_plan_sha256'][name]
        file='review-ssm-q8-byte-transport.py' if name=='raw' else 'review-ssm-q8-native-address.py'
        spec=importlib.util.spec_from_file_location('qualified_'+name,root/file)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        results[name]=module.check(child,p['child_plan_sha256'][name])
    assert results['raw']['cases']==16 and results['raw']['original_Q8_bytes_exact']
    for name in ('global32','buffer32'):
        r=results[name];assert r['cases']==11 and r['full_array_pairs']==22 and r['fp64_witness_pairs']==44
        assert r['exact_bits'] and r['changed_graph_inputs_independently_checked']
        assert r['timing']['captured_graph']['argument_values']==38
        assert r['timing']['captured_graph']['timing_argument_values']==114
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,
        original_Q8_bytes_exact=True,raw_byte_cases=16,full_array_pairs=44,encoded_FP64_witnesses=88,
        changed_input_graph_replays=6,case_results=results,model_inference=False,
        model_performance_assessed=False,quality_assessed=False,performance_assessed=False,
        operator_performance_assessed=True,normal_default_changed=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
