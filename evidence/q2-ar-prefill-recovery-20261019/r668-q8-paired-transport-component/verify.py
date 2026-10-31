# SPDX-License-Identifier: MIT
"""Independent raw duration, archive hash, frozen-source and retirement checks."""
import csv,hashlib,json,math,subprocess
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];s=read(root/'strong-closure.json');v=read(H/'verification.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()==s['plan_sha256']
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
for key,name in [('runner_source_sha256','window-runner.py'),('local_driver_sha256','drive-window.py'),('launcher_sha256','launch-window.py'),('external_checker_sha256','external-check.py')]:assert sha(H/name)==p[key]
replay=read(H/'remote-full-array-replay.json')
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert replay['passed']and replay['identical_to_frozen_review']and replay['GPU_used']is False
assert replay['artifact_hashes_verified']==s['artifact_hashes']and replay['artifact_hashes_reverified_after_replay']
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==29
local=0
for name,want in s['artifact_hashes'].items():
    if Path(name).name=='arrays.bin.gz':continue
    assert sha(root/name)==want,name;local+=1
assert local==v['local_artifact_hashes_verified']==28
saved=read(root/'independent-review.json');assert saved['passed']and saved['plan_sha256']==s['plan_sha256']
assert all(saved[k]==val for k,val in replay['full_array_cpu_replay'].items())
assert saved['full_output_pairs']==103 and saved['FP64_witnesses']==76
q=saved['case_results']['numerical'];assert q['timed_complete_arrays']==168
assert q['graph_contract']==dict(graphs=5,nodes=14,edges=9,explicit_pointer_arguments=42,native_rows_per_CTA=1,candidate_rows_per_CTA=1,threads=64)
release=read(root/'release.json');external=read(H/'external-check.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert external['passed']and external['boot_matches']and external['model_metadata_unchanged']and external['receipts_match']
assert len(external['scans'])==2
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
assert s['passed']and s['independent_review_exit_code']==0 and s['commands']==[dict(case='numerical',index=0,actual_exit_code=0)]
assert not release['future_grant']and release['lease_policy']=='owner-waived-five-fds'
raw=[json.loads(line,parse_float=Decimal)for line in(root/'numerical/fixture.stdout.jsonl').read_text().splitlines()]
raw=[x for x in raw if 'timing_round'in x];assert len(raw)==28
report=read(H/'publication.json');assert report['decision']=='NO_SUPPORTED_OPERATOR_BENEFIT_RETAIN_OFF'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
csv_rows=list(csv.DictReader((D/'Q8-PAIRED-TRANSPORT-COMPONENT-R668-SAMPLES.csv').open()))
assert len(csv_rows)==28
for source,row in zip(raw,csv_rows):
    assert int(row['M'])==source['m']and int(row['round'])==source['timing_round']and int(row['calls'])==96
    assert row['status']==('warmup'if source['warmup']else'measured')
    assert row['first']==('candidate'if source['first']else'native')
    assert Fraction(row['native_event_ms'])==Fraction(source['native_ms'])
    assert Fraction(row['candidate_event_ms'])==Fraction(source['candidate_ms'])
for m in ['16384','13312']:
    rows=[x for x in raw if str(x['m'])==m and not x['warmup']];assert len(rows)==12
    native=sum(Fraction(x['native_ms'])for x in rows)/1152
    candidate=sum(Fraction(x['candidate_ms'])for x in rows)/1152
    assert Fraction(report['timing'][m]['native_ms_per_call_exact'])==native
    assert Fraction(report['timing'][m]['candidate_ms_per_call_exact'])==candidate
    assert native<candidate
    for order in [0,1]:
        selected=[x for x in rows if x['first']==order];assert len(selected)==6
        na=sum(Fraction(x['native_ms'])for x in selected);ca=sum(Fraction(x['candidate_ms'])for x in selected)
        expected=float((ca/na-1)*100)
        assert math.isclose(expected,report['timing'][m]['orders'][str(order)]['latency_delta_percent'],rel_tol=1e-12,abs_tol=1e-12)
assert report['timing']['13312']['orders']['0']['latency_delta_percent']<0<report['timing']['13312']['orders']['1']['latency_delta_percent']
build=read(H/'build-result.json');assert build['numerical_object_recompiled']is False
for pin in [build['object'],build['image'],build['binary']]:assert sha(R/pin['path'])==pin['sha256']
assert build['complete_numerical_graph_and_timing_fixture_body_unchanged']and build['original_array_FP64_and_rejection_oracles_unchanged']
normal=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in normal['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
current=read(E/'CURRENT.json')
assert not current['goal_complete']and not current['goal_achieved']and not current['owned_gpu_work_remaining']
assert current['active_gpu_window']is None and current['runtime']is None and current['latest_release']['release_sha256']==v['release_sha256']
for n in ['build-thermal/result.json','method-thermal/result.json','freeze-test-thermal/result.json','freeze-thermal/result.json','collection-replay-thermal/result.json','publication-thermal/result.json']:assert read(H/n)['exit_code']==0
result=dict(passed=True,GPU_used=False,new_model_work=False,all28local_artifacts_rehashed=True,
    all29remote_hashes_and_full_saved_array_replay_verified=True,frozen_source_and_object_pins_unchanged=True,
    independent_fraction_timing_arithmetic=True,all28pairs_and_both_orders_preserved=True,
    complete_native_normal_artifacts_unchanged=True,complete_array_FP64_graph_and_timing_helpers_unchanged=True,
    exact_strong_release_external_binding=True,no_model_rate_or_quality_claim=True,normal_default_changed=False,
    goal_complete=False,future_grant=False)
(H/'publication-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
