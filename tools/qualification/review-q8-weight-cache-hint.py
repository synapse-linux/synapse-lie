# SPDX-License-Identifier: MIT
"""Original full Q8 oracle, selected-CU control, same one-row graph geometry."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


common=load('weight_hint_original_oracles','review-q8-subwave-pairs.py')
identity=load('weight_hint_qualifier_identity','q8-weight-cache-hint-client-compose.py')
SCHEMA='synapse-lie.q8-weight-cache-hint-component.v1'


def check(root,wanted):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==wanted
    plan=json.loads(raw)
    assert plan['schema']==SCHEMA
    assert plan['graph_symbols']==dict(native=identity.CONTROL_SYMBOL,candidate=identity.CANDIDATE_SYMBOL)
    for name,digest in plan['staged_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    assert json.loads((root/'fixture-exit.json').read_bytes())['actual_exit_code']==0
    logs=[json.loads(line)for line in(root/'fixture.stdout.jsonl').read_text().splitlines()]
    assert len(logs)==79
    assert all(any(k in row for k in ('case','graph_bank','graph_node','graph_edge','timing_round','complete'))for row in logs)
    assert logs[-1]==dict(complete=True,cases=13,records=103,graph_replays=3,refusals=21,
                         timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)
    cases=[row for row in logs if 'case'in row];assert len(cases)==13
    for i,row in enumerate(cases):
        assert set(row)=={'case','m','changed_graph','fp64_max_abs'}
        assert row['case']==i and row['m']==([16384]*5+[13312]*5+[16384]*3)[i]
        assert row['changed_graph']==(i>=10)
        value=row['fp64_max_abs']
        assert type(value)in(int,float)and math.isfinite(value)and value>=0
    arrays=common.original.arrays(root/'arrays.bin.gz')
    timing=common.original.timing(logs,conditioned=True)
    for row in timing.values():
        row['candidate_ms_per_call']=row.pop('paired_ms_per_call')
        for pair in row['all_pairs']:pair['candidate_ms']=pair.pop('paired_ms')
    return dict(**arrays,passed=True,
        graph_contract=common.original.graph_contract(logs,plan['graph_symbols'],64,1),
        loaded_codeobjects=common.loaded(root,plan),timing=timing,
        selected_CU_control=True,model_inference=False,quality_assessed=False)


if __name__=='__main__':
    import sys
    import traceback
    root,wanted=Path(sys.argv[1]),sys.argv[2];result=dict(passed=False,plan_sha256=wanted)
    try:result.update(check(root,wanted))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
