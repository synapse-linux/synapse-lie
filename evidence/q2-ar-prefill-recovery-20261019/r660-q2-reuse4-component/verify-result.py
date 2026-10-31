# SPDX-License-Identifier: MIT
"""Independent exact-decimal timing and complete qualification/state checks."""
import csv,hashlib,json,math,subprocess
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-10),(a,b)
p=read(H/'window-plan.json');root=H/p['label'];r=read(H/'result.json')
v=read(H/'verification.json');s=read(root/'strong-closure.json');release=read(root/'release.json')
q=read(root/'independent-review.json');replay=read(H/'independent-exact-CPU-replay.json')
assert r['passed'] and v['passed'] and r['GPU_used'] and not r['model_inference']
assert not r['model_performance_measured'] and not r['normal_default_changed']
assert sha(root/'strong-closure.json')==r['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==r['release_sha256'] and release['passed']
assert s['commands']==[dict(case='native-reuse4',index=0,actual_exit_code=0)]
assert s['independent_review_exit_code']==0
assert replay['full_array_cpu_replay']==q and replay['saved_review_exactly_reproduced']
assert replay['saved_artifact_hashes_reverified_after_replay']
assert replay['all_artifact_hashes']==s['artifact_hashes'] and len(s['artifact_hashes'])==r['artifact_hashes_verified']==40
assert not v['exact_independent_CPU_replay_pending'] and read(H/'replay-exit.json')['actual_exit_code']==0
part,=q['components']
assert q['complete_array_pairs']==33 and q['fp64_witnesses']==1056
assert q['changed_input_graph_replays']==3 and q['graph_dependency_edges']==1
assert q['changed_descriptor_graph_replays']==part['changed_descriptor_graph_replays']==3
assert part['descriptor_graph_groups']==r['descriptor_graph_groups']
assert [x['reused_expert_groups']for x in r['descriptor_graph_groups']]==[109,0,109]
assert part['exact_bits'] and part['full_loaded_storage_exact'] and part['explicit_descriptor_count_verified']
assert part['candidate_argument_count']==13 and part['candidate_private_kernarg_bytes']==100
assert len(part['arrays'])==33 and all(x['sha256']==x['candidate_sha256']for x in part['arrays'])
assert part['full_zero_input_checked'] and part['full_guards_and_finite_outputs_checked']
events=[json.loads(x)for x in (root/'native-reuse4/fixture.stdout.jsonl').read_text().splitlines()]
samples=[x for x in events if x.get('timing')]
assert len(samples)==16 and sum(not x['warmup']for x in samples)==12
csv_path=next(R/name for name in r['performance_files_sha256']if name.endswith('.csv'))
published=list(csv.DictReader(csv_path.open()));assert len(published)==16
for before,after in zip(samples,published,strict=True):
    assert after['distribution']==('uniform40'if before['pattern']==7 else 'skewed')
    assert int(after['round'])==before['sample'] and int(after['case'])==before['case']
    assert after['warmup']==str(before['warmup']) and after['order']==before['order']
    assert float(after['control_ms'])==before['native_ms'] and float(after['candidate_ms'])==before['candidate_ms']
    assert int(after['calls_per_arm'])==before['repeats']==8
    assert int(after['conditioning_calls'])==before['conditioning_calls']==2
    close(100*(Fraction(str(before['candidate_ms']))/Fraction(str(before['native_ms']))-1),after['latency_delta_percent'])
for name,pattern in [('uniform40',7),('skewed',8)]:
    rows=[x for x in samples if x['pattern']==pattern and not x['warmup']];assert len(rows)==6
    summary,=[x for x in r['summary']if x['distribution']==name]
    def means(xs):return [sum(Fraction(str(x[k]))for x in xs)/len(xs)for k in ['native_ms','candidate_ms']]
    a,b=means(rows);close(a,summary['control_ms']);close(b,summary['candidate_ms'])
    close(100*(b/a-1),summary['latency_delta_percent'])
    assert summary['faster_pairs']==sum(x['candidate_ms']<x['native_ms']for x in rows)
    for order in ['AB','BA']:
        cell=[x for x in rows if x['order']==order];assert len(cell)==3
        a,b=means(cell);close(a,summary['orders'][order]['native_ms']);close(b,summary['orders'][order]['candidate_ms'])
        close(100*(b/a-1),summary['orders'][order]['latency_delta_percent'])
assert r['decision']['favorable_distributions']==['skewed']
assert r['decision']['all_pairs_and_both_orders_favorable']==['skewed']
assert r['decision']['opposite_order_signs']==['uniform40']
assert r['decision']['regressing_mean_distributions']==['uniform40']
assert not r['decision']['normal_model_admission'] and r['decision']['minimum_gain_threshold']is None
for name,want in r['performance_files_sha256'].items():assert sha(R/name)==want
for section in ['source_sha256','analysis_source_sha256']:
    for name,want in p[section].items():assert sha(R/name)==want
external=read(H/'external-check.json');assert external['passed']and len(external['scans'])==2
assert all(not row['kfd']and not row['owned_pids']and not any(row['groups'].values())for row in external['scans'])
assert external['release_sha256']==r['release_sha256']
state_path=H.parent/'CURRENT.json';state=read(state_path);sync=read(H/'campaign-state-reconciliation.json')
before=read(H/'campaign-state-before-R660.json')
old=subprocess.check_output(['git','show',before['source_commit']+':'+str(state_path.relative_to(R))],cwd=R)
assert hashlib.sha256(old).hexdigest()==before['sha256']==sync['previous_sha256']
assert sha(state_path)==sync['current_sha256']
old_state=json.loads(old)
changed={k for k in old_state.keys()|state.keys()if old_state.get(k)!=state.get(k)}
assert changed==set(sync['changed_top_level_keys'])
assert old_state['selected_build']==state['selected_build']
assert old_state['selected_normal_build']==state['selected_normal_build']
selected=read(H.parent/'r655-ssm-grid4-normal8k/decision.json')
assert state['selected_build']==state['selected_normal_build']['build_root']==selected['selected_build']==r['selected_build']
assert state['latest_release']['release_sha256']==r['release_sha256']
assert state['active_runtime']is None and state['active_gpu_window']is None and not state['owned_gpu_work_remaining']
assert not state['goal_achieved'] and not r['goal_complete']
# The old campaign pointer did not change the actual frozen model-test inputs.
model_plan=read(H.parent/'r655-ssm-grid4-normal8k/window-plan.json')
assert model_plan['local_inputs']['qwen-control'].startswith('build/hc-up-panel-normal-r648/')
assert model_plan['local_inputs']['qwen-candidate'].startswith('build/ssm-grid4-normal-r654/')
for binary in state['selected_normal_build']['binaries'].values():assert sha(R/binary['path'])==binary['sha256']
assert r==read(R/'docs/development/validation/qwen-q2-reuse4-component-r660-2026-10-31.json')
out=dict(passed=True,CPU_only=True,new_GPU_work=False,
    all16samples_and_warmup_exclusion_recomputed=True,both_distributions_and_both_order_strata_verified=True,
    full_saved_CPU_replay_and_all40hashes_verified=True,numerical_graph_typed_frame_loaded_image_gates_verified=True,
    external_retirement_bound=True,campaign_state_matches_actual_qualified_R655_selection=True,
    frozen_model_baselines_were_already_pinned_correctly=True,global_model_admission_claimed=False,
    MTP_paused=True,future_grant=False,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
