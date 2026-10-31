# SPDX-License-Identifier: MIT
"""One sealed Q2 traversal comparison with full arrays, graph ABI and images."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
SCHEMA='synapse-lie.q2-reuse4-window.v1'
CASES=['native-reuse4']
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']==SCHEMA and p['cases']==CASES and len(p['component_specs'])==1
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    scope=p['component_specs'][0]
    assert scope['case']==scope['directory']=='native-reuse4' and scope['comparison_id']==1
    case=root/scope['directory'];assert sha(case/'plan.json')==scope['plan_sha256']
    child=json.loads((case/'plan.json').read_bytes())
    for name,digest in child['staged_sha256'].items():assert sha(case/name)==digest,name
    spec=importlib.util.spec_from_file_location('complete_grid4_reader',case/'review-q2-reuse4.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    q=reader.check(case,scope['plan_sha256'])
    assert q['full_array_pairs']==33 and q['fp64_witnesses']==1056
    assert q['graph_replays']==3 and q['graph_dependency_edges']==1
    assert q['changed_descriptor_graph_replays']==3 and q['same_descriptor_multiset_and_addresses']
    assert q['actual_GPU_launch_proven']and q['full_loaded_storage_exact']and q['explicit_descriptor_count_verified']
    assert q['candidate_argument_count']==13 and q['candidate_private_kernarg_bytes']==100
    archive=case/'arrays.bin.gz'
    return dict(passed=True,plan_sha256=want,components=[q],
        raw_archives=[dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size)],
        complete_array_pairs=33,fp64_witnesses=1056,changed_input_graph_replays=3,changed_descriptor_graph_replays=3,
        complete_loaded_image_roles=2,original_argument_prefix=12,candidate_arguments=13,
        graph_dependency_edges=1,model_inference=False,quality_assessed=False,
        operator_performance_assessed=True,model_performance_assessed=False,
        normal_default_changed=False,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];result=dict(passed=False,plan_sha256=want)
    try:result.update(check(root,want))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
    raise SystemExit(0 if result['passed']else 1)
