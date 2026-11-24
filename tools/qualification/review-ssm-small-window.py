# SPDX-License-Identifier: MIT
"""Three independently sealed comparisons with unchanged full-array oracles."""
import hashlib,importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('ssm_small_component',
    Path(__file__).with_name('review-ssm-small-tile.py'))
component=importlib.util.module_from_spec(spec);spec.loader.exec_module(component)
SCHEMA='synapse-lie.ssm-small-tile-window.v1'

def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_text());assert p['schema']==SCHEMA
    assert p['cases']==['native-bk2','native-bk4','bk2-bk4']
    assert len(p['component_specs'])==3
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    results={}
    for index,case in enumerate(p['cases']):
        part=p['component_specs'][index]
        assert part['case']==case and type(part['comparison_id'])is int and part['comparison_id']==index+1
        assert part['directory']==case and part['plan_file']==f'component-{index+1}.json'
        sub=root/case;expected=root/part['plan_file']
        assert sha(expected)==part['plan_sha256']==sha(sub/'plan.json')
        child=json.loads((sub/'plan.json').read_text())
        assert child['comparison_id']==index+1 and child['schema']==component.SCHEMA
        assert child['cases']==['fixture']and child['function_symbols']==part['function_symbols']
        result=component.check(sub,part['plan_sha256'])
        assert result['cases']==11 and result['graph_replays']==3
        assert result['full_array_pairs']==22 and result['fp64_witness_pairs']==44
        assert result['timed_complete_array_comparisons']==48 and result['negative_controls']==22
        assert result['exact_bits']and result['guards']and result['changed_graph_inputs_independently_checked']
        assert result['timing']['captured_graph']==dict(nodes=4,argument_values=38,
            dependency_edges=3,exact_function_symbols=True,timing_nodes=12,
            timing_argument_values=114,timing_edges=10)
        assert result['timing']['conditioning']['graph_replays_per_arm']==8
        results[case]=result
    # Every retained complete output under the identical deterministic operands
    # must agree across all three processes as well as within each comparison.
    reference=results['native-bk2']['arrays']
    assert all(row['parent_sha256']==row['candidate_sha256']for row in reference)
    assert all(value['arrays']==reference for value in results.values()),'Different retained operand/output corpus'
    return dict(components=results,all_three_comparisons_complete=True,
        all_retained_full_arrays_identical_across_processes=True,
        full_array_pairs=66,unique_case_shapes=11,unique_FP64_witness_records=44,
        FP64_witness_records_checked_across_comparisons=132,
        timed_complete_array_comparisons=144,model_inference=False,
        quality_assessed=False,normal_default_changed=False)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
