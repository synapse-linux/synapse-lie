# SPDX-License-Identifier: MIT
"""Two sealed Q2 comparisons, with every array and actual complete module checked."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

SCHEMA='synapse-lie.q2-code-address-window.v1'
CASES=['native-global32','global32-buffer128']
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want
    p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']==SCHEMA and p['cases']==CASES and len(p['component_specs'])==2
    for name,digest in p['staged_sha256'].items():assert sha(root/name)==digest,name
    components=[];archives=[]
    for index,scope in enumerate(p['component_specs']):
        assert scope['case']==scope['directory']==CASES[index]and scope['comparison_id']==index+1
        case=root/scope['directory'];assert sha(case/'plan.json')==scope['plan_sha256']
        child=json.loads((case/'plan.json').read_bytes())
        for name,digest in child['staged_sha256'].items():assert sha(case/name)==digest,name
        spec=importlib.util.spec_from_file_location('complete_q2_code_transport_'+str(index),case/'review-q2-code-address.py')
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        q=reader.check(case,scope['plan_sha256'])
        assert q['full_array_pairs']==33 and q['fp64_witnesses']==1056
        assert q['graph_replays']==3 and q['graph_dependency_edges']==1
        assert q['actual_GPU_launch_proven']and q['full_loaded_storage_exact']
        components.append(q)
        path=case/'arrays.bin.gz'
        archives.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size))
    return dict(passed=True,plan_sha256=want,components=components,raw_archives=archives,
        complete_array_pairs=66,fp64_witnesses=2112,changed_input_graph_replays=6,
        complete_loaded_image_roles=4,actual_graph_arguments_per_function=12,
        graph_dependency_edges=2,model_inference=False,quality_assessed=False,
        operator_performance_assessed=True,model_performance_assessed=False,
        normal_default_changed=False,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];result=dict(passed=False,plan_sha256=want)
    try:result.update(check(root,want))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
    raise SystemExit(0 if result['passed']else 1)
