# SPDX-License-Identifier: MIT
"""Publish all frozen model results, including slow samples and failed R554."""
import csv,hashlib,json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');review=read(r/'independent-review.json')
replay=read(H/'independent-exact-CPU-replay.json');external=read(H/'external-check.json');strong=read(r/'strong-closure.json');release=read(r/'release.json')
assert v['passed']and review['passed']and replay['passed']and external['passed']
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert sha(H/'window-plan.json')==sha(r/'plan.json')==strong['plan_sha256']==release['plan_sha256']
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
for n,d in strong['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n in ['qwen-control','qwen-candidate']else r/n)==d,n
for group in ['source_sha256','source_dependencies_sha256']:
 for n,d in p[group].items():assert sha(R/n)==d,n
assert all(read(H/n/'result.json')['exit_code']==0 for n in ['collection-thermal','replay-thermal'])
measured=[x for x in review['runs']if x['performance_assessed']]
def aggregate(runs):
 points=[x for run in runs for x in run['points']]
 return dict(PP=len(points)*2048e9/sum(x['prefill_ns']for x in points),
  AR=len(points)*128e9/sum(x['decode_ns']for x in points),
  prefill_ns=sum(x['prefill_ns']for x in points),decode_ns=sum(x['decode_ns']for x in points),
  total_ns=sum(x['total_ns']for x in points),frontiers=len(points),
  PP_token_count=len(points)*2048,AR_output_count=len(points)*128)
arms={arm:aggregate([x for x in measured if x['case'].startswith(arm)])for arm in ['control','candidate']}
delta={k:(arms['candidate'][k]/arms['control'][k]-1)*100 for k in ['PP','AR']}
pairs=[]
for suffix in ['a','b']:
 a,b=[aggregate([next(x for x in measured if x['case']==arm+'-'+suffix)])for arm in ['control','candidate']]
 pairs.append(dict(pair=suffix,control=a,candidate=b,PP_delta_percent=(b['PP']/a['PP']-1)*100,AR_delta_percent=(b['AR']/a['AR']-1)*100))
profiles=review['profiles'];ledger=review['profile_ledgers'][0]
target_delta=(profiles[1]['target_ns']/profiles[0]['target_ns']-1)*100
assert sum(ledger['kernel_delta_ns'].values())==ledger['interval_deltas_ns']['kernel_ns']and ledger['closure_residual_ns']==0
peaks={};memory=[]
for i,name in enumerate(p['cases']):
 observations=read(r/('case-'+str(i)+'-'+name+'.observations.json'))
 for row in observations:
  for k,value in row['sensors'].items():
   if isinstance(value,int)and 'temp'in k:peaks[k]=max(peaks.get(k,value),value)
 memory.append(dict(case=name,samples=len(observations),host_available_min_kib=min(x['memory_available_kib']for x in observations)))
base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report=base/'Q2-WEIGHT-PANEL-MODEL256K-R555.md';curve=report.with_suffix('.csv');samples=base/'Q2-WEIGHT-PANEL-MODEL256K-R555-SAMPLES.csv'
fields=['context','control_PP','candidate_PP','PP_delta_percent','control_AR','candidate_AR','AR_delta_percent','PP_positive_pairs','AR_positive_pairs']
with curve.open('w')as f:
 w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
 for point in review['points']:w.writerow(dict(context=point['context'],control_PP=point['control']['PP'],candidate_PP=point['candidate']['PP'],PP_delta_percent=point['PP_delta_percent'],control_AR=point['control']['AR'],candidate_AR=point['candidate']['AR'],AR_delta_percent=point['AR_delta_percent'],PP_positive_pairs=point['PP_positive_pairs'],AR_positive_pairs=point['AR_positive_pairs']))
with samples.open('w')as f:
 fields=['case','candidate','measured','warmup','context','PP','AR','prefill_ns','decode_ns','total_ns','checkpoint_capture_ns','checkpoint_restore_ns','snapshot_payload_bytes'];w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
 for run in review['runs']:
  for point in run['points']:w.writerow(dict(case=run['case'],candidate=run['candidate'],measured=run['performance_assessed'],warmup=run['predeclared_process_warmup'],context=point['context'],PP=point['pp_tps'],AR=point['tg_tps'],**{k:point[k]for k in fields if k.endswith('_ns')or k=='snapshot_payload_bytes'}))
text='''<!-- SPDX-License-Identifier: MIT -->
# Original-Q2 model weight panels through256K — R555

The complete scope, review, collection, exact independent CPU replay and external
closure pass. The private model integration is **not promoted**: matched aggregate
prefill is lower and the two measured pairs disagree. Preserve the resident
component benefit and actual-model Q2 consumer reduction; this is not a permanent
algorithm veto. A matched prepared-native memory control is the next diagnostic.

Same exact captured R553 binary OFF/ON, original read-only Qwen Q2 and identical
physical corpus. C1 AR/noMTP, PP2048/chunk2048/TG128, capacity262273/YaRN2,
RAM0/liveOFF/SSD0, normal core corpus-walk. Two full-process warmups and four
ABBA walks cover every2048-token frontier through262144. Two separate full256K/TG1
traces are diagnostic only. Snapshot transfer is excluded from suffix PP/TG and
included in totals; every warm/slow sample is retained.

## Complete comparison

'''
text+=f"Equal-token PP: **{arms['control']['PP']:.6f} -> {arms['candidate']['PP']:.6f} tok/s ({delta['PP']:+.6f}%)**.\n\n"
text+=f"Ordinary AR guard: {arms['control']['AR']:.6f} -> {arms['candidate']['AR']:.6f} tok/s ({delta['AR']:+.6f}%). Decode dispatch is unchanged; this is an end-to-end guard.\n\n"
text+='| Pair | Control PP | Candidate PP | PP delta |\n|---|---:|---:|---:|\n'
for row in pairs:text+=f"| {row['pair']} | {row['control']['PP']:.3f} | {row['candidate']['PP']:.3f} | {row['PP_delta_percent']:+.6f}% |\n"
text+=f"\n{sum(x['PP_delta_percent']>0 for x in review['points'])}/128 mean cells improve; {sum(x['PP_positive_pairs']==2 for x in review['points'])}/128 improve in both pairs. No context cutoff is fitted to these rows. The four measured runs, not only a fast cell, decide normal admission.\n\n"
text+='| Context | Control PP | Candidate PP | PP delta | Control AR | Candidate AR | PP positive pairs |\n|---:|---:|---:|---:|---:|---:|---:|\n'
for q in review['points']:text+=f"| {q['context']} | {q['control']['PP']:.3f} | {q['candidate']['PP']:.3f} | {q['PP_delta_percent']:+.6f}% | {q['control']['AR']:.3f} | {q['candidate']['AR']:.3f} | {q['PP_positive_pairs']}/2 |\n"
text+='\n## Actual model and attribution\n\n'
text+=f"48 original-source packs and6144panel consumers execute across128prefill chunks. No pack/panel consumer enters ordinary decode. Actual complete native/panel loaded images, all physical prefixes and full128-ID vectors pass. This is output-stream equivalence to the retained original-Q2 path, not a task-quality or full-logit/F32-fidelity gate.\n\nThe diagnostic down consumer is {profiles[0]['target_ns']/1e9:.6f} -> {profiles[1]['target_ns']/1e9:.6f}s ({target_delta:+.6f}%). Summed prefill kernels instead change by {ledger['interval_deltas_ns']['kernel_ns']/1e9:+.6f}s: down contributes {ledger['kernel_delta_ns']['Q2 down complete consumer']/1e9:+.6f}s and other kernels contribute {(ledger['interval_deltas_ns']['kernel_ns']-ledger['kernel_delta_ns']['Q2 down complete consumer'])/1e9:+.6f}s. Signed kernel/overlap/gap/span closure residual is zero. This locates the deficit but does not identify its cause; the separate sequential profiles are not an unprofiled paired timing experiment. No clock normalization or hardware-bandwidth ceiling is asserted.\n\n"
text+='## Charged model preparation and lifecycle\n\nThe mirror is15,854,469,120bytes (14.765625GiB), allocated once per model; its original codes/scales/padding are preserved without requantization. Full requested-context session memory, deferred scratch and the existing reserve are charged before allocation.\n\n| Run | Load to ready ms | Panel preparation ms | Mirror bytes |\n|---|---:|---:|---:|\n'
for run in [*profiles,*review['runs']]:
 policy=run['policy'];prep=policy['panel_preparation'];text+=f"| {run['case']} | {policy['load_to_ready_ns']/1e6:.3f} | {prep.get('preparation_ns',0)/1e6:.3f} | {prep.get('mirror_bytes',0)} |\n"
text+='\nHost available memory and device-memory counters are sampled; no exact device high-water claim follows. Native minimum host availability is approximately60.6GiB in measured walks versus45.9GiB with panels. Package/GPU sensor values and clocks remain saved without tuning. Successful model/session close and two external owned-process/KFD scans pass; real-device fault/retry qualification is separate.\n\n'
text+=f"## Provenance and release\n\nPlan `{sha(H/'window-plan.json')}`; binary `{p['candidate_binary_sha256']}`; same saved numerical objects and all36parent GPU images unchanged, one additional qualified panel image. Previous R554 OFF image-check failure and actual exit1 remain preserved; no frozen R554 assertion or result was rewritten.\n\n148/148 hashes, exact CPU replay, all8case exits/frozen review/launcher/collector/external checks pass. Strong `{v['strong_sha256']}`; release `{v['release_sha256']}` at `{release['released_at']}`. Leases=[] under owner-waived-five-fds; no waived-lock operation is claimed. No job/waiter/reservation/future grant remains. R509/R520 stays selected, MTP optimization paused.\n"
report.write_text(text)
result=dict(schema='synapse-lie.q2-panel-model256k-result.v1',passed=True,workload_passed=True,independent_CPU_replay_passed=True,external_closure_passed=True,
 binary_sha256=p['candidate_binary_sha256'],plan_sha256=sha(H/'window-plan.json'),source_commit_at_freeze=p['source_commit'],
 arms=arms,pairs=pairs,delta_percent=delta,curve_cells=128,mean_PP_positive_cells=sum(x['PP_delta_percent']>0 for x in review['points']),both_pairs_PP_positive_cells=sum(x['PP_positive_pairs']==2 for x in review['points']),
 panel_consumer_profile_delta_percent=target_delta,profile_ledger=ledger,
 component_benefit_retained=True,model_delivery_decision='NOT_PROMOTED_MATCHED_MEMORY_CONTROL_NEXT',normal_default_changed=False,normal_selected='R509/R520',MTP_optimization_paused=True,
 original_model_launch_verified=True,actual_one_time_pack_calls_per_candidate_model=48,actual_panel_calls_in_profile=6144,actual_profile_chunks=128,
 complete_physical_prefixes_and128_output_ID_vectors_match=True,quality_assessed=False,full_logits_assessed=False,
 mirror_bytes=15854469120,sampled_memory=memory,temperature_peaks_mC=peaks,
 preparation=[dict(case=x['case'],load_to_ready_ns=x['policy']['load_to_ready_ns'],panel=x['policy']['panel_preparation'])for x in [*profiles,*review['runs']]],
 actual_launch_exit_code=0,artifact_hashes_verified=148,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],release_at=release['released_at'],
 leases=[],lease_policy=p['lease_policy'],future_grant=False,active_gpu_window=None,
 report=dict(path=str(report.relative_to(R)),sha256=sha(report)),curve=dict(path=str(curve.relative_to(R)),sha256=sha(curve)),samples=dict(path=str(samples.relative_to(R)),sha256=sha(samples)),
 receipt_sha256={str(f.relative_to(R)):sha(f)for f in [H/'verification.json',H/'external-check.json',H/'independent-exact-CPU-replay.json',r/'independent-review.json',r/'strong-closure.json',r/'release.json']},
 next='Build a matched resident-prepared-native control over the same panel owner and saved kernel;separate footprint/preparation from consumer selection before any new full-curve comparison. No unchanged numerical build or speculative context cutoff.')
path=R/'docs/development/validation/qwen-q2-panel-model256k-result-2026-10-29.json';path.write_text(json.dumps(result,indent=2)+'\n')
cpath=H.parent/'CURRENT.json';c=read(cpath);c['active_gpu_window']=None;c['owned_gpu_work_remaining']=False;c['q2_panel_model256k_result']=dict(record=str(path.relative_to(R)),sha256=sha(path),passed=True,decision=result['model_delivery_decision'],PP_delta_percent=delta['PP'],AR_delta_percent=delta['AR'],normal_default_changed=False);c['latest_actual_release']=dict(label=p['label'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True);c['current_work']='R555 full original-Q2 scope passes8cases/frozen review/148hashes/exact CPUreplay/strong-release/two external scans. Equal-token PP1345.462->1323.006(-1.669%);paired signs disagree. Actual Q2 down trace improves6.034%,but other stages slower;retain component,do not promote whole-model integration. R509/R520/MTPpause stay.';c['next']=c['next_action']=c['next_available_safe_action']=result['next'];c['last_goal_turn_classification']=dict(classification='progress',evidence='Complete R555 model/launch/memory/lifecycle/curve qualified and all samples published;full-model observed regression and opposite pair directions change next action to matched memory control. No work remains in that released window.');cpath.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(record=str(path.relative_to(R)),report=str(report.relative_to(R)),passed=True,PP_delta_percent=delta['PP'],AR_delta_percent=delta['AR'],decision=result['model_delivery_decision'],GPU_used_for_publication=False)))
