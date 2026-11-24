# SPDX-License-Identifier: MIT
"""Independently recompute reported rates and keep the short result's limits."""
import csv
import hashlib
import json
import math
from pathlib import Path

R=Path.cwd();H=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label']
record=R/'docs/development/validation/qwen-hc-moe-balanced-model8k-2026-10-29.json';d=read(record)
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
assert d['passed']and v['passed']and replay['passed']and d['artifact_hashes_verified']==148
assert d['plan_sha256']==sha(H/'window-plan.json')==sha(root/'plan.json')
assert sha(root/'strong-closure.json')==d['strong_sha256']==v['strong_sha256']
assert sha(root/'release.json')==d['release_sha256']==v['release_sha256']
assert d['exact_independent_CPU_replay']and replay['saved_review_exactly_reproduced']
samples=list(csv.DictReader((R/d['raw_sample_csv']).open()))
assert len(samples)==32
assert {(r['case'],int(r['context']))for r in samples}=={(name,n)for name in p['cases']for n in p['depths']}
assert len({(r['case'],r['context'])for r in samples})==32
for row in samples:
    assert row['profiled']==str(row['case'].startswith('profile-'))
    assert row['warmup']==str(row['case'].endswith('warmup'))
    assert row['candidate']==str('candidate'in row['case'])
    assert row['performance_assessed']==str(not row['case'].startswith('profile-')and not row['case'].endswith('warmup'))
    assert float(row['PP_tps'])==2048e9/int(row['prefill_ns'])
    assert float(row['AR_tps'])==128e9/int(row['decode_ns'])
measured=[r for r in samples if r['performance_assessed']=='True'];assert len(measured)==16
for point in d['points']:
    for role,flag in [('control','False'),('candidate','True')]:
        cells=[r for r in measured if r['candidate']==flag and int(r['context'])==point['context']]
        assert len(cells)==2
        for metric,column,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
            assert point[role][metric]==2*tokens*1e9/sum(int(r[column])for r in cells)
    assert point['PP_positive_pairs']==point['AR_positive_pairs']==1
for role,flag in [('control','False'),('candidate','True')]:
    cells=[r for r in measured if r['candidate']==flag]
    for metric,column,tokens in [('PP_tps','prefill_ns',2048),('AR_tps','decode_ns',128)]:
        assert d['equal_token_aggregate'][role][metric]==len(cells)*tokens*1e9/sum(int(r[column])for r in cells)
assert d['assessment']['model_PP_gain_demonstrated']is False
assert d['assessment']['minimum_gain_cutoff']is None
assert d['assessment']['component_benefit_retained']and d['full_context_model_gate_pending']
assert not d['normal_default_changed']and not d['task_quality_assessed']
assert d['sampled_CPU_peak_C']<=100 and not d['ports_verified']and d['leases']==[]
for name in ['collection-thermal','publication-thermal']:
    assert read(H/name/'result.json')['exit_code']==0
save=dict(passed=True,GPU_used=False,original_model_gate_complete=True,
    independent_CSV_rate_recalculation=True,all32samples_preserved=True,
    short_model_gain_unproven=True,component_positive_retained=True,
    full_context_and_normal_admission_open=True,record_sha256=sha(record))
(H/'final-checks.json').write_text(json.dumps(save,indent=2)+'\n')
print(json.dumps(save),flush=True)
