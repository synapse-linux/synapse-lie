# SPDX-License-Identifier: MIT
"""Original exact array/timing oracle over actual same-geometry distinct modules."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('q8_cu_original',Path(__file__).with_name('review-q8-subwave-pairs.py'))
source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
SCHEMA='synapse-lie.q8-cu-mode-component.v1'


def check(root,wanted):
    root=Path(root)
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==wanted
    plan=json.loads(raw)
    assert plan['schema']==SCHEMA
    assert 'mul_mat_vec_q8_k_cu_mode' in plan['graph_symbols']['candidate']
    assert 'mul_mat_vec_q8_k_cooperative' in plan['graph_symbols']['native']
    for name,digest in plan['staged_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
    logs=[json.loads(line) for line in (root/'fixture.stdout.jsonl').read_text().splitlines()]
    assert len(logs)==79
    assert logs[-1]==dict(complete=True,cases=13,records=103,graph_replays=3,
        refusals=21,timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)
    cases=[row for row in logs if 'case' in row]
    assert len(cases)==13
    for index,row in enumerate(cases):
        assert set(row)=={'case','m','changed_graph','fp64_max_abs'}
        assert row['case']==index and row['m']==([16384]*5+[13312]*5+[16384]*3)[index]
        assert row['changed_graph']==(index>=10)
        import math
        assert type(row['fp64_max_abs']) in (int,float) and math.isfinite(row['fp64_max_abs']) and row['fp64_max_abs']>=0
    result=source.original.arrays(root/'arrays.bin.gz')
    timing=source.original.timing(logs,conditioned=True)
    for row in timing.values():
        row['candidate_ms_per_call']=row.pop('paired_ms_per_call')
        for pair in row['all_pairs']:pair['candidate_ms']=pair.pop('paired_ms')
    return dict(**result,passed=True,graph_contract=source.original.graph_contract(logs,plan['graph_symbols'],64,1),
        loaded_codeobjects=source.loaded(root,plan),timing=timing,model_inference=False,quality_assessed=False)
