# SPDX-License-Identifier: MIT
"""Frozen complete SSM arrays, history, graph, loaded-module and timing review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw)
    assert p['schema']=='synapse-lie.ssm-current-stages-window.v1'
    assert p['cases']==['numerical']and p['performance_assessed']is False
    for n,w in p['staged_sha256'].items():
        with(root/n).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==w,n
    raw=(root/'numerical/plan.json').read_bytes()
    assert raw==(json.dumps(p['child_plans']['numerical'],sort_keys=True,indent=2)+'\n').encode()
    assert hashlib.sha256(raw).hexdigest()==p['child_plan_sha256']['numerical']
    ex=json.loads((root/'numerical/fixture-exit.json').read_bytes())
    assert ex['actual_exit_code']==0 and ex['timed_out']is False
    spec=importlib.util.spec_from_file_location('saved_token_buffer',root/'review-ssm-current-stages.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    q=reader.check(root/'numerical',p['child_plan_sha256']['numerical'])
    assert q['passed']and q['full_array_pairs']==22 and q['fp64_witness_pairs']==44
    assert q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
    assert q['changed_graph_coefficients_independently_checked']['coefficient_values']==122880
    assert type(q['stage_intervals_qualified'])is bool
    assert q['optimization_speedup_claim']is False
    return dict(passed=True,plan_sha256=want,actual_GPU_launch_proven=True,
        full_array_pairs=22,FP64_witness_pairs=44,changed_input_graph_replays=3,
        case_results=dict(numerical=q),model_inference=False,
        model_performance_assessed=False,quality_assessed=False,performance_assessed=False,
        operator_performance_assessed=False,observation_perturbation_assessed=True,observation_qualified=q['stage_intervals_qualified'],normal_default_changed=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
    raise SystemExit(0 if out['passed']else 1)
