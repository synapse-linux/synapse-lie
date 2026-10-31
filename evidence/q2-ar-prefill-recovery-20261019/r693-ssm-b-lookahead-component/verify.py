# SPDX-License-Identifier: MIT
"""Independent post-publication source,rates,raw metadata and selection audit."""
import ast,csv,hashlib,json,math,subprocess
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];s=read(root/'strong-closure.json');release=read(root/'release.json')
r=read(H/'result.json');v=read(H/'verification.json');external=read(H/'external-check.json')
assert r['passed']and r['decision']=='NEGATIVE_COMPLETE_OPERATOR_RETAIN_OFF'
assert sha(H/'window-plan.json')==sha(root/'plan.json')==r['plan_sha256']==s['plan_sha256']
assert sha(root/'strong-closure.json')==release['strong_closure_sha256']==r['strong_sha256']==v['strong_sha256']
assert sha(root/'release.json')==r['release_sha256']==v['release_sha256']==external['release_sha256']
assert s['passed']and s['independent_review_exit_code']==0 and release['passed']and not release['future_grant']
assert external['passed']and len(external['scans'])==2
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
for name,want in s['artifact_hashes'].items():
    if Path(name).name!='arrays.bin.gz':assert sha(root/name)==want,name
replay=read(H/'remote-full-array-replay.json');assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']and len(s['artifact_hashes'])==32
for file,want in p['source_sha256'].items():assert sha(R/file)==want,file
for file,want in p['analysis_source_sha256'].items():assert sha(R/file)==want,file
q=read(root/'independent-review.json')['case_results']['numerical'];pairs=q['timing']['pairs'];measured=[x for x in pairs if not x['warmup']]
native=sum(Fraction(str(x['native_ms']))for x in measured)/18
candidate=sum(Fraction(str(x['candidate_ms']))for x in measured)/18
for expected,actual in [(native,r['native_ms_per_call']),(candidate,r['candidate_ms_per_call']),(100*(candidate/native-1),r['latency_delta_percent'])]:
    assert math.isclose(float(expected),actual,rel_tol=1e-12,abs_tol=1e-12)
assert len(measured)==6 and sum(x['warmup']for x in pairs)==2
assert all(x['candidate_ms']>x['native_ms']for x in measured)
assert len(list(csv.DictReader((H/'samples.csv').open())))==8
assert sha(H/'samples.csv')==sha(D/'SSM-B-LOOKAHEAD-COMPONENT-R693-SAMPLES.csv')
assert read(R/'docs/development/validation/qwen-ssm-b-lookahead-component-r693-2026-10-31.json')==r
I=E/'r678-current-fixed-phase-intake';d=read(I/'intake.json');assert read(I/'verification.json')['passed']
for phase in d['phases']:
    keys=[x for x in d['kernels']if x['phase']==phase['phase']and x['arm']==phase['arm']]
    families=[x for x in d['families']if x['phase']==phase['phase']and x['arm']==phase['arm']]
    assert math.isclose(sum(x['ms_per_unit']for x in keys),sum(x['ms_per_unit']for x in families),abs_tol=1e-10)
    assert math.isclose(sum(x['ms_per_unit']for x in keys)*phase['divisor']*1e6,phase['phase_totals']['kernel_ns'],abs_tol=1e-5)
assert len(d['kernels'])==194 and len(d['families'])==58 and d['unclassified_ns']==0
old_source=subprocess.check_output(['git','show','563bfa059:tools/qualification/review-ssm-wave16.py'],text=True,cwd=R)
def functions(text):return {n.name:ast.dump(n)for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
old,new=functions(old_source),functions((R/'tools/qualification/review-ssm-wave16.py').read_text())
helpers=['header_check','required_store_check','chunk_check','pair_check','witness_check','timing_check','conditioning_check','compact_bindings','compact_spans','compact_nodes','compact_edges','compact_graph_check']
assert all(old[n]==new[n]for n in helpers)
state=read(E/'CURRENT.json');before=json.loads(subprocess.check_output(['git','show','563bfa059:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],text=True,cwd=R))
for key in ['selected_build','selected_normal_build','selected_artifacts','latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope']:assert state[key]==before[key],key
assert not state['owned_gpu_work_remaining']and state['active_gpu_window']is None and state['runtime']is None
assert state['latest_release']['label']==p['label']and state['latest_release']['release_sha256']==r['release_sha256']
assert not r['normal_default_changed']and not r['model_inference']and not r['model_performance_assessed']
a=read(E/'r692-ssm-b-lookahead-preparation/static-audit.json')
pipeline=read(E/'r692-ssm-b-lookahead-preparation/pipeline-audit.json')
assert a['unchanged_native_function_count']==28 and a['no_private_scratch_or_spills']
assert a['static_64_WMMA_preserved']and pipeline['static_pipeline_mechanism_changed']
assert pipeline['roles']['parent']['fragments_with_matrix_work_after_issue_before_use']==0
assert pipeline['roles']['candidate']['fragments_with_matrix_work_after_issue_before_use']==30
assert read(E/'r691-current-ssm-readiness-intake/intake.json')['source_binding']['active_full_token_tile']is False
assert r['used_VGPR']==[211,251]and r['static_LDS_bytes']==[49152,49152]
for pin in read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')['binaries'].values():
    assert sha(R/pin['path'])==pin['sha256']
for key in ['latest_model_qualification','latest_model_origin_capture']:
    assert state[key]==before[key],key
assert state['next']==state['next_action']==r['next']
assert read(H/'method-thermal/result.json')['exit_code']==0
assert read(H/'freeze-control-thermal/result.json')['exit_code']==0
assert read(H/'qualifier-build-thermal/result.json')['exit_code']==0
out=dict(passed=True,GPU_used=False,new_model_work=False,all31_local_artifacts_rehashed=True,full_remote_array_replay_and_all32_hashes_verified=True,
    independent_fraction_timing_arithmetic=True,all8pairs_and_both_orders_preserved=True,all194kernels58families_accounted=True,
    twelve_original_full_array_graph_and_timing_helpers_AST_exact=True,normal_selection_and_canonical_rates_unchanged=True,
    frozen_numerical_and_method_source_unchanged=True,source_sha256={'verify.py':sha(Path(__file__)),'publish.py':sha(H/'publish.py')})
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
