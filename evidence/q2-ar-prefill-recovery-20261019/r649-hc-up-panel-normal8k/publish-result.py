# SPDX-License-Identifier: MIT
"""Publish actual normal delivery, including all samples and preparation costs."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=read(H/'result.json');p=read(H/'window-plan.json');r=H/p['label']
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json');external=read(H/'external-check.json')
review=read(r/'independent-review.json');strong=read(r/'strong-closure.json');release=read(r/'release.json')
assert all(q['passed']for q in (x,v,replay,external,review,strong,release))
assert replay['saved_review_exactly_reproduced'] and x['actual_case_exits']==[0]*8
for name,want in strong['artifact_hashes'].items():
 f=R/p['local_inputs'][name]if name in ('qwen-control','qwen-candidate')else r/name
 assert sha(f)==want,name
assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']>=150
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
build=read(H.parent/'r648-hc-up-panel-normal-preparation/build-receipt.json')
for pin in [*build['archives'].values(),*build['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
accepted=x['retained_benefit_for_normal_delivery']
report=D/'HC-UP-PANEL-NORMAL8K-R649.md';sample=D/'HC-UP-PANEL-NORMAL8K-R649-SAMPLES.csv'
shutil.copyfile(H/'samples.csv',sample)
a=x['aggregate'];pairs=x['pairs'];runs={z['case']:z for z in review['runs']}
lines=['<!-- SPDX-License-Identifier: MIT -->','# R649: actual automatic normal HC delivery, 2K–8K','',
 'Eight original-model commands, both masked preflights, frozen independent',
 'review, owned keeper and exact unchanged saved CPU review pass. This measures',
 'saved normal R627 against automatic normal R648, with no HC feature override.',
 f"All {v['artifact_hashes_verified']} collected/pinned artifact hashes and two external scans pass.",'',
 f"Matched unprofiled PP: {a['control']['PP']:.6f} -> {a['candidate']['PP']:.6f} tok/s ({a['PP_delta_percent']:+.6f}%).",
 f"AB {pairs[0]['PP_delta_percent']:+.6f}%, BA {pairs[1]['PP_delta_percent']:+.6f}%.",
 f"Ordinary AR: {a['control']['AR']:.6f} -> {a['candidate']['AR']:.6f} tok/s ({a['AR_delta_percent']:+.6f}%).",
 'Decode dispatch is unchanged: the AR delta is a guard, not an isolated gain.',
 ('Accept automatic normal delivery and retain its small prefill benefit.'if accepted else 'Do not select the new normal artifact from this comparison; preserve every result.'),
 'No minimum gain floor, timing-selected context cutoff or task-quality claim.',
 'MTP optimization remains paused. Overall 2300 PP / 37 ordinary AR remains open.','',
 '## Protocol and every measured frontier','',
 'Actual original Qwen Q2 GGUF, exact physical corpus, shared C17 core client.',
 'C1 AR/noMTP, PP2048/chunk2048/TG128; 2K/4K/6K/8K frontiers.',
 'Capacity262273/Yarn2, RAM0/liveOFF/SSD0; automatic temporary snapshots',
 'restore the preceding prefix. Snapshot capture/restore is retained separately',
 'and excluded from new-suffix PP/TG. Rates divide tokens by summed phase time.',
 'Two separate 8K/TG1 profiles, two full process warmups, four measured ABBA walks.',
 'The capture wrapper runs only after measurement; normal selection needs no',
 'HC diagnostic environment variable. No GPU numerical body was changed here.','',
 '| Context | R627 PP | Automatic HC PP | PP change | PP AB | PP BA | R627 AR | Automatic HC AR | AR change |',
 '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for i,z in enumerate(x['points']):
 changes=[(runs['control-'+s]['points'][i]['prefill_ns']/runs['candidate-'+s]['points'][i]['prefill_ns']-1)*100 for s in ['a','b']]
 lines.append(f"| {z['context']} | {z['control']['PP']:.6f} | {z['candidate']['PP']:.6f} | {z['PP_delta_percent']:+.6f}% | {changes[0]:+.6f}% | {changes[1]:+.6f}% | {z['control']['AR']:.6f} | {z['candidate']['AR']:.6f} | {z['AR_delta_percent']:+.6f}% |")
lines+=['','## Every complete walk and raw sample','',
 '| Process | PP tok/s | AR tok/s | Role |','|---|---:|---:|---|']
for case,z in x['walk_aggregates'].items():
 lines.append(f"| {case} | {z['PP']:.6f} | {z['AR']:.6f} | {'warmup, excluded'if case.endswith('warmup')else'measured'} |")
lines+=['','[All 24 samples](HC-UP-PANEL-NORMAL8K-R649-SAMPLES.csv) retain exact',
 'integer nanoseconds: eight predeclared warmup points and sixteen measured.',
 'All 26 physical-prefix requests and complete output vectors pass, including',
 '24 complete 128-ID streams and both single-token diagnostic outputs.',
 'No sample is dropped, rescaled or replaced by historical measurements.','',
 '## Actual preparation, memory and dispatch','',
 'Read-only metadata and each case identify 96 original F16 HC-up tensors,',
 'M10240/K320. The candidate preserves every original 16-bit value in a',
 'lossless panel layout; it adds 629145600 bytes (600 MiB), with original weights',
 'still resident. Source/shape/target/headroom checks, sticky failure and',
 'shared C17 borrow/drain/retirement remain active. No F32/F16 narrowing.',
 'Control R627 allocates zero HC mirrors and launches zero HC packs.',
 'The candidate prepares 96 mirrors before first embedding; no pack/allocation',
 'occurs inside inference. It launches 46 deferred + 48 view consumers per chunk:',
 '376 panel calls/profile, versus 376 native calls in control. No opposite',
 'target or HC panel call appears in ordinary decode. Other call counts/geometry',
 'match. The two selected native images in control and all three panel/packer',
 'images in candidate are verified as complete exact images in each case.',
 'This is not a complete live-module inventory claim.','',
 '| Case | Candidate HC preparation ms | Additional HC bytes | HC GPU packs |',
 '|---|---:|---:|---:|']
for z in x['one_time_model_preparation']:
 q=z['model_preparation'];ns=f"{q['preparation_ns']/1e6:.6f}"if q else 'not instrumented'
 lines.append(f"| {z['case']} | {ns} | {z['HC_mirror_bytes']} | {z['HC_pack_calls']} |")
lines+=['', 'Candidate preparation includes allocation/pack/drain and is model-load cost',
 'outside request PP/TG. R627 has no corresponding HC-specific timer; an absent',
 'record is not a measured zero total model-load latency.','',
 '## Separate diagnostic pair and exact timing closure','',
 '| Profile quantity | Native ms | Automatic HC ms | Delta ms |',
 '|---|---:|---:|---:|']
old,new=review['profiles'];ledger=review['profile_ledgers'][0]
for label,a0,a1 in [('HC target kernel sum',old['target_ns'],new['target_ns']),('All prefill kernel sum',old['prefill']['kernel_ns'],new['prefill']['kernel_ns']),('Prefill device span',old['prefill']['span_ns'],new['prefill']['span_ns']),('Model-load GPU pack sum',old['GPU_pack_ns'],new['GPU_pack_ns'])]:
 lines.append(f'| {label} | {a0/1e6:.6f} | {a1/1e6:.6f} | {(a1-a0)/1e6:+.6f} |')
assert ledger['closure_residual_ns']==0
lines+=['',f"All paired kernel deltas sum to {ledger['interval_deltas_ns']['kernel_ns']/1e6:+.6f}ms; closure residual 0ns.",
 'The complete per-kernel ledger remains in the bound result receipt. This',
 'single ordered profile pair is diagnostic, not model-throughput evidence or',
 'proof of cache/TLB/occupancy/bandwidth cause. No unmeasured ceiling is used.','',
 '## Scope, closure and selected artifacts','',
 f"Run `{p['label']}`; plan SHA256 `{x['plan_sha256']}`.",
 f"Strong SHA256 `{v['strong_sha256']}`.",
 f"Release SHA256 `{v['release_sha256']}` at `{release['released_at']}`.",
 f"Keeper/launcher exit0; elapsed {x['driver_elapsed_s']:.6f}s.",
 'Two external scans verify owned PID/start/groups absent, empty KFD, unchanged',
 'boot/model stat and exact release tail. Scans precede CPU replay; no later',
 'fresh scan is claimed. Owner-waived leases=[]/ports=[]: no waived operation,',
 'port availability check, peer notice or future grant is claimed.',
 f"Lossless archive: {v['collection_transport']['archive_bytes']} bytes, SHA256 `{v['collection_transport']['archive_sha256']}`.",
 'Raw traces/code images/archive remain retained outside Git. Both benchmark',
 'binaries are excluded from transport and hash-verified against retained copies.','',
 'Same numerical-body full256K evidence is R647, including all negative cells;',
 'this fresh normal-delivery performance comparison is 2K–8K only. A fresh',
 'normal256K curve and task-quality/Terminal Bench are not claimed.','',
 '[Bound result/evidence receipt](../../../../../development/validation/qwen-hc-up-panel-normal8k-r649-2026-10-31.json).',
 '[Frozen scope](HC-UP-PANEL-NORMAL8K-R649-PLAN.md).',
 '[Full256K exact-body model comparison](HC-UP-PANEL-MODEL256K-R647.md).','']
for role,pin in build['binaries'].items():lines.append(f"- {role}: `{pin['path']}`, SHA256 `{pin['sha256']}`.")
report.write_text('\n'.join(lines)+'\n')
receipt=dict(schema='lie.qwen.hc-up-panel-normal8k.r649.v1',passed=True,GPU_used=True,model_inference=True,
 quality_assessed=False,model_performance_assessed=True,plan_sha256=x['plan_sha256'],results=x,
 source_sha256=p['source_sha256'],frozen_staged_sha256=p['staged_sha256'],
 evidence_sha256={str(f.relative_to(R)):sha(f)for f in [H/'window-plan.json',H/'result.json',H/'verification.json',H/'independent-exact-CPU-replay.json',H/'external-check.json',H/'actual-window-driver-result.json',H/'capture-build-receipt.json',H/'method-checks.json',H/'freeze-checks.json']},
 report_sha256=sha(report),sample_csv_sha256=sha(sample),normal_delivery_accepted=accepted,
 normal_build='R648'if accepted else'R627',
 actual_normal_automatic_launch_verified=True,diagnostic_HC_override_used=False,
 same_numerical_body_full256K='R647',fresh_normal256K_curve=False,
 postprocessors_sha256={str(f.relative_to(R)):sha(f)for f in [H/'analyze-result.py',H/'publish-result.py']},
 all_original_artifact_hashes_verified=True,exact_CPU_replay=True,MTP_paused=True,
 future_grant=False,goal_complete=False)
f=R/'docs/development/validation/qwen-hc-up-panel-normal8k-r649-2026-10-31.json';f.write_text(json.dumps(receipt,indent=2)+'\n')
(H/'publication.json').write_text(json.dumps(dict(passed=True,report=str(report.relative_to(R)),receipt=str(f.relative_to(R)),receipt_sha256=sha(f),all24samples_published=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,PP_delta_percent=a['PP_delta_percent'],normal_delivery_accepted=accepted)))
