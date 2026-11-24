# SPDX-License-Identifier: MIT
"""Publish the complete GPU operator result, including all warmup/order data."""
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json')
s=read(r/'strong-closure.json');release=read(r/'release.json');review=read(r/'independent-review.json')
replay=read(H/'remote-full-array-replay.json');external=read(H/'external-check.json');driver=read(H/'actual-window-driver-result.json')
assert all(z['passed']for z in [v,s,release,review,replay,external])
assert driver['actual_child_exit_code']==v['actual_launch_exit']==0 and not driver['timeout']and driver['error']is None
assert s['commands']==[dict(case='numerical',index=0,actual_exit_code=0)]and s['independent_review_exit_code']==0
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==read(H/'external-check-exit.json')['actual_exit_code']==0
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not z['kfd']and not z['owned_pids']and not any(z['groups'].values())for z in external['scans'])
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']and len(s['artifact_hashes'])==32
for name,want in s['artifact_hashes'].items():
 if Path(name).name!='arrays.bin.gz':assert sha(r/name)==want,name
q=review['case_results']['numerical'];timing=q['timing'];pairs=timing['pairs']
assert q['full_array_pairs']==22 and q['private_full_array_pairs']==10 and q['native_tail_control_cases']==6
assert q['fp64_witness_pairs']==44 and q['negative_controls']==22 and q['timed_complete_array_comparisons']==48
assert q['exact_bits']and q['guards']and q['changed_graph_inputs_independently_checked']
assert q==replay['full_array_cpu_replay']['case_results']['numerical']
assert len(pairs)==8 and len([z for z in pairs if not z['warmup']])==6
orders=[]
for first in [0,1]:
 z=[z for z in pairs if not z['warmup']and z['first']==first];assert len(z)==3
 a=sum(z['native_ms']for z in z)/9;b=sum(z['candidate_ms']for z in z)/9
 orders.append(dict(first=first,native_ms=a,candidate_ms=b,latency_delta_pct=(b/a-1)*100,pairs=3))
benefit=timing['latency_delta_pct']<0 and all(z['latency_delta_pct']<0 for z in orders)
rows=[dict(round=z['timing_round'],warmup=z['warmup'],first='native'if z['first']==0 else'candidate',calls=z['calls'],native_graph_ms=z['native_ms'],candidate_graph_ms=z['candidate_ms'],native_ms_per_call=z['native_ms']/3,candidate_ms_per_call=z['candidate_ms']/3,latency_delta_pct=(z['candidate_ms']/z['native_ms']-1)*100)for z in pairs]
sample=D/'SSM-GRID4-FIXED-COMPONENT-R651-SAMPLES.csv'
with sample.open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
build=read(H/'build-result.json');audit=read(H.parent/'r650-ssm-grid4-fixed-preparation/ISA-audit-final.json')
for pin in [build['binary'],build['object'],build['image']]:assert sha(R/pin['path'])==pin['sha256']
for file,want in build['source_sha256'].items():assert sha(R/file)==want,file
assert not build['numerical_object_recompiled']
telemetry={}
for f in r.glob('*.observations.json'):
 for row in read(f):
  for name,t in row.get('sensors',{}).items():
   if '/temp'in name and isinstance(t,int):telemetry[name]=max(telemetry.get(name,t),t)
assert telemetry and all(z<=100000 for k,z in telemetry.items()if k.startswith('k10temp/'))
result=dict(schema='lie.qwen.ssm-grid4-fixed.component.r651.v1',passed=True,actual_GPU_test=True,
 actual_fixture_exit_code=0,frozen_independent_review_exit_code=0,actual_driver_exit_code=0,
 exact_saved_full_array_CPU_replay=True,full_array_pairs=22,private_full_array_pairs=10,
 native_tail_control_cases=6,FP64_witness_pairs=44,one_bit_negative_controls=22,
 graph_replays=3,timed_complete_array_comparisons=48,exact_bits=True,guards=True,
 compared_bytes_per_arm=q['compared_bytes'],timing=timing,order_strata=orders,
 retained_component_benefit_for_model_followup=benefit,minimum_gain_threshold=None,context_cutoff_fitted=False,
 selected_normal='R648',normal_default_changed=False,model_inference=False,model_performance_assessed=False,
 operator_performance_assessed=True,quality_assessed=False,MTP_paused=True,
 hardware_cache_bank_occupancy_or_bandwidth_cause_assessed=False,
 artifact_hashes_verified=32,local_artifact_hashes_verified=31,raw_arrays_retained_remote=True,
 raw_arrays_collected_locally=False,raw_arrays_bytes=replay['raw_arrays_bytes'],
 loaded_codeobjects=q['loaded_codeobjects'],observed_temperature_maxima_mC=telemetry,
 plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 released_at=release['released_at'],driver_elapsed_s=driver['elapsed_s'],external_scans=2,
 external_scans_precede_CPU_replay=True,lease_policy=p['lease_policy'],leases=[],ports=[],
 waived_actions_claimed=False,future_grant=False,goal_complete=False)
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
report=D/'SSM-GRID4-FIXED-COMPONENT-R651.md'
lines=['<!-- SPDX-License-Identifier: MIT -->','# R651: actual current SSM fixed-grid GPU operator comparison','',
 'Fixture, frozen independent review, keeper/driver and exact post-release',
 'full-array CPU replay all exit0. All32 artifact hashes verify:31metadata',
 'files locally,one complete compressed array archive remotely before/after',
 'the independent replay. No new GPU run was required for the replay.','',
 f"Complete operator: **{timing['native_ms_per_call']:.6f} -> {timing['candidate_ms_per_call']:.6f} ms**",
 f"(**{timing['latency_delta_pct']:+.6f}% latency**); {timing['improving_pairs']}/6 measured pairs improve.",
 ('Retain this component benefit for actual shared-model qualification.'if benefit else'Retain all data; no consistent component benefit is accepted.'),
 'Normal R648 remains selected and MTP optimization remains paused.',
 'This is operator latency, not model PP/TG or task-quality evidence.','',
 '## Actual numerical, graph and module checks','',
 'The exact R650 object is linked without recompiling numerical kernels.',
 'The current LDS-colour native and fixed4 candidate retain original Q8 codes/',
 'scales, existing F16 operand reconstruction, F32 accumulation/convolution,',
 'BM256/BN128/BK2/WM8/WN1, wave32/block256,211VGPR/48KiBLDS and zero spills.',
 'Both have the full12-argument160-byte ABI. All26native functions/metadata',
 'remain exact. Only the fixed16x64block mapping differs in numerical source;',
 'the compiler also changes address/dual-issue scheduling. No new precision',
 'conversion, allocation, stream or extra operator launch.','',
 '- Eleven cases and22 complete allocation-array pairs pass exact bits,guards,',
 '  required stores and inactive tails. Five2048-row cases/10pairs execute the',
 '  private variant; six native-tail controls are explicitly separate.',
 '- All44independent FP64 witnesses pass. The checker rejects22deliberate',
 '  one-bit complete-array corruptions; poisoned matching outputs cannot pass.',
 '- Three changed-input graph replays pass. Captured proof covers16actual',
 '  kernel nodes,152argument values and13dependency edges across numerical/',
 '  timing graphs. Exact function identities and actual loaded complete code',
 '  images pass for both symbols. Neighboring shapes refuse without stores.',
 '- All48timed complete-array comparisons pass. The full4,800,633,024-byte',
 '  uncompressed paired archive remains losslessly retained remotely.',
 '- Sixteen focused CPU CTests/sanitizers,60method refusals and20fresh-state',
 '  controls pass before GPU admission. All numerical/FP64/store/graph/timing',
 '  oracle bodies are preserved; the shared fixed-row descriptor names the',
 '  actual grid4 variant and keeps legacy qualification kinds intact.','',
 '## Every timing sample','',
 'HIP events cover three complete projection+boundary operators per arm,',
 'using three distinct44.56MBweight banks and separate output buffers.',
 'Eight conditioning graph replays/24calls per arm per round are excluded',
 'from events. Both declared warmups are retained and excluded from the mean.',
 'No measured sample is dropped, no gain floor or fitted cutoff is used.','',
 '| Round | Warmup | First | Native ms/operator | Fixed4 ms/operator | Latency change |',
 '|---:|---|---|---:|---:|---:|']
for z in rows:lines.append(f"| {z['round']} | {'yes'if z['warmup']else'no'} | {z['first']} | {z['native_ms_per_call']:.6f} | {z['candidate_ms_per_call']:.6f} | {z['latency_delta_pct']:+.6f}% |")
lines+=['','[All raw event and normalized samples](SSM-GRID4-FIXED-COMPONENT-R651-SAMPLES.csv).','',
 '| First arm | Native ms/operator | Fixed4 ms/operator | Latency change |','|---|---:|---:|---:|']
for z in orders:lines.append(f"| {'native'if z['first']==0 else'candidate'} | {z['native_ms']:.6f} | {z['candidate_ms']:.6f} | {z['latency_delta_pct']:+.6f}% |")
lines+=['', 'This is the complete operator effect in the synthetic matched problem.',
 'No cache/LDS-conflict/occupancy/bandwidth cause or model-throughput gain is',
 'inferred from static packets or this timing. Original logical source-request',
 'bytes are unchanged. The next model comparison must retain current R648 HC/',
 'SSM defaults, verify actual new launches and measure the canonical corpus.','',
 '## Closure and remaining gate','',f"Run `{p['label']}`,planSHA256 `{result['plan_sha256']}`.",
 f"StrongSHA256 `{v['strong_sha256']}`.",f"ReleaseSHA256 `{v['release_sha256']}` at `{release['released_at']}`.",
 f"Keeper elapsed {driver['elapsed_s']:.6f}s; all actual exits0.",
 'Two external scans verify ownedPID/start/groups absent,empty KFD,unchanged',
 'boot/model stat and exact registry release tail. Scans precede CPU replay;',
 'no later fresh scan claimed. Owner-waivedleases=[]/ports=[];no waived action,',
 'port availability check,peer notice or future grant is claimed.',
 f"Observed peakCPU {telemetry['k10temp/temp1_input']/1000:.3f}C; no tuning.",'',
 '- [x] Execute complete GPU numerics,actual graphs/loaded image and all timings.',
 '- [x] Strong closure/release,external scans,hashes and exact full CPU replay.',
 '- [ ] Wire the qualified private operator into the actual shared model caller.',
 '- [ ] Measure PP2048/chunk2048/TG128 C1AR corpus against selected R648,',
 '      retaining warmups,ABBA,all outputs,unchanged decode guard and closure.',
 '- [ ] Complete the existing full-context/normal-delivery gates before default.',
 'Overall P01/P05 and2300PP/37ordinaryAR remain open.','',
 '[Bound result receipt](../../../../../development/validation/qwen-ssm-grid4-fixed-component-r651-2026-10-31.json).',
 '[Frozen scope](SSM-GRID4-FIXED-COMPONENT-R651-PLAN.md).',
 '[R650 implementation/CPU/ISA](SSM-GRID4-FIXED-PREPARATION-R650.md).','']
report.write_text('\n'.join(lines))
receipt=dict(schema='lie.qwen.ssm-grid4-fixed.qualification.r651.v1',passed=True,result=result,
 actual_GPU_numerical_qualified=True,operator_performance_assessed=True,model_performance_assessed=False,
 source_sha256=build['source_sha256'],frozen_staged_sha256=p['staged_sha256'],report_sha256=sha(report),sample_csv_sha256=sha(sample),
 evidence_sha256={str(f.relative_to(R)):sha(f)for f in [H/'window-plan.json',H/'verification.json',H/'result.json',H/'remote-full-array-replay.json',H/'external-check.json',H/'actual-window-driver-result.json',H/'build-result.json',H/'method-checks.json',H/'freeze-checks.json']},
 postprocessor_sha256=sha(Path(__file__)),normal_default_changed=False,selected_normal='R648',MTP_paused=True,future_grant=False,goal_complete=False)
f=R/'docs/development/validation/qwen-ssm-grid4-fixed-component-r651-2026-10-31.json';f.write_text(json.dumps(receipt,indent=2)+'\n')
(H/'publication.json').write_text(json.dumps(dict(passed=True,report=str(report.relative_to(R)),receipt=str(f.relative_to(R)),receipt_sha256=sha(f),all8timing_rounds_published=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,latency_delta_pct=timing['latency_delta_pct'],improving_pairs=timing['improving_pairs'],orders=orders,retained_for_model=benefit,normal_default_changed=False)))
