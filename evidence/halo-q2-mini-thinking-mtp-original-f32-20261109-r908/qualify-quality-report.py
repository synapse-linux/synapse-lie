# SPDX-License-Identifier: MIT
"""Replay the metadata-only reader against the actual completed reference."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('current_Mini_quality_reader',H/'compare-quality.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
methods=[]
for name,pin in m.METHODS.items():
    path=m.R/'tools/qualification'/name
    assert m.sha(path)==pin
    methods.append(m.load('unchanged_'+name[:-3],path))
rows,plan,pins=m.rows(m.REFERENCE,tuple(methods))
assert len(rows)==19 and sum(row['passed']for row in rows)==18
assert sum(row['exception_type']is not None for row in rows)==0
reference=m.read(m.REFERENCE/'native-diagnostics-off-vs-on.json')['totals']['on']
actual={owner:{key:sum(r['counters'][owner][key]for r in rows)for key in names}
        for owner,names in m.COUNTERS.items()}
assert actual==reference['counters']
assert sum(r.get('strongest_exact_roundtrip_period')is not None for r in rows)==reference['exact_periodic_roundtrip_tasks']
assert sum(r['primary_trajectory_available']for r in rows)==19
def private_key_absent(value):
    if isinstance(value,dict):
        assert not {'job_id','message','arguments','content','token_ids','output_ids'}&value.keys()
        for x in value.values():private_key_absent(x)
    elif isinstance(value,list):
        for x in value:private_key_absent(x)
private_key_absent(rows)
root=m.REFERENCE/plan['label']
task=plan['evaluation']['jobs'][0]['task']
before,after=(m.read(root/'q2'/(task+'-'+s+'.json'))for s in ('before','after'))
refused=[]
for owner,key in [('scheduler','failed'),('completions','empty_open'),('token_loops','episodes')]:
    for bad in (-1,True):
        changed=copy.deepcopy(after);changed[owner][key]=bad
        try:m.counter_deltas(before,changed)
        except AssertionError:refused.append(owner+'/'+key+'/'+repr(bad))
        else:raise AssertionError('Invalid native counter accepted')
assert len(refused)==6
try:m.collected(H)
except m.NotReady:incomplete_refused=True
else:raise AssertionError('Current incomplete Mini treated as complete')
for path in(H/'compare-quality.py',Path(__file__)):ast.parse(path.read_text())
for name in ('session.py','review.py','trial_result.py','executor_outcomes.py','make-summary.py'):
    assert (H/name).read_bytes()==(m.REFERENCE/name).read_bytes()
out=dict(passed=True,CPU_only=True,source_sha256=m.sha(H/'compare-quality.py'),
    actual_reference_tasks=19,actual_reference_reward_one=18,actual_reference_exceptions=0,
    actual_reference_anomaly_totals_match=True,method_source_sha256=m.METHODS,
    reference_receipts=pins,native_counter_refusals=refused,current_incomplete_scope_refused=incomplete_refused,
    no_private_payload_keys_exported=True,current_Mini_changed=False,new_GPU_work=False,future_grant=False)
(H/'quality-report-controls.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k not in ('reference_receipts','method_source_sha256','native_counter_refusals')}))
