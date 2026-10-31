# SPDX-License-Identifier: MIT
"""Publish every matched frontier/order/sample after actual closure and replay."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
x=read(H/'result.json');p=read(H/'window-plan.json');r=H/p['label'];review=read(r/'independent-review.json')
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json');external=read(H/'external-check.json')
assert all(q['passed']for q in (x,v,replay,external))
assert replay['saved_review_exactly_reproduced']and x['artifact_hashes_verified']==174
strong=read(r/'strong-closure.json');release=read(r/'release.json')
for name,want in strong['artifact_hashes'].items():
 f=R/p['local_inputs'][name]if name=='qwen-bench'else r/name
 assert sha(f)==want,name
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
report=D/'HC-UP-PANEL-MODEL8K-R646.md';sample=D/'HC-UP-PANEL-MODEL8K-R646-SAMPLES.csv'
shutil.copyfile(H/'samples.csv',sample)
a=x['aggregate'];pairs=x['pairs'];order=review['points']
lines=['<!-- SPDX-License-Identifier: MIT -->','# R646: actual original-Q2 HC panel model comparison, 2K–8K','',
 'All eight original-model commands, frozen independent review, driver and exact',
 'saved CPU replay pass. All174artifact hashes and two external retirement scans',
 'pass. This is actual original-Q2 inference through the shared C17 owner, not',
 'a CPU fixture or projected operator gain. Both complete native/private consumer',
 'images and the packer are observed byte-exact in both comparison arms.','',
 f"Matched unprofiled PP is {a['control']['PP']:.6f} to {a['candidate']['PP']:.6f} tok/s",
 f"({a['PP_delta_percent']:+.6f}%). AB {pairs[0]['PP_delta_percent']:+.6f}%, BA {pairs[1]['PP_delta_percent']:+.6f}%.",
 'All four PP means and all eight PP pairs improve. Retain this small benefit for',
 'the complete context follow-up; no arbitrary gain floor discards it.',
 f"Ordinary AR is {a['control']['AR']:.6f} to {a['candidate']['AR']:.6f} tok/s",
 f"({a['AR_delta_percent']:+.6f}%), an unchanged-dispatch guard, not a decode gain.",
 'Normal R627 remains selected pending full-context and normal-delivery gates.',
 'MTP optimization remains paused. No task-quality assessment is included.','',
 '## Every matched frontier','',
 'C1 AR/noMTP, PP2048/chunk2048/TG128, exact same original physical corpus.',
 'Same executable/path, only prepared-native versus panel. Capacity262273 and',
 'Yarn2 retain the historical full-context protocol. RAM/live/SSD prefix caches',
 'are off; existing automatic snapshots restore the preceding exact prefix.',
 'Snapshot capture/restore is separately recorded and excluded from new-suffix',
 'PP/TG. Aggregate rates divide total tokens by total measured phase time.',
 'They are not arithmetic means of the four context rates.','',
 '| Context | Native PP | Panel PP | PP change | PP AB | PP BA | Native AR | Panel AR | AR change |',
 '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
measured=[z for z in x['walk_aggregates']if z in ('control-a','candidate-a','candidate-b','control-b')]
runs={z['case']:z for z in review['runs']}
for i,row in enumerate(x['points']):
 assert order[i]['PP_positive_pairs']==2
 ab=[]
 for suffix in ('a','b'):
  old=runs['control-'+suffix]['points'][i]['prefill_ns'];new=runs['candidate-'+suffix]['points'][i]['prefill_ns'];ab.append((old/new-1)*100)
 lines.append(f"| {row['context']} | {row['control']['PP']:.6f} | {row['candidate']['PP']:.6f} | {row['PP_delta_percent']:+.6f}% | {ab[0]:+.6f}% | {ab[1]:+.6f}% | {row['control']['AR']:.6f} | {row['candidate']['AR']:.6f} | {row['AR_delta_percent']:+.6f}% |")
lines+=['','## Complete walks and every sample','',
 '| Process | PP tok/s | AR tok/s | Role |','|---|---:|---:|---|']
for case,values in x['walk_aggregates'].items():
 lines.append(f"| {case} | {values['PP']:.6f} | {values['AR']:.6f} | {'warmup, excluded from measured means'if case.endswith('warmup')else'measured'} |")
lines+=['', '[All24warmup/measured samples](HC-UP-PANEL-MODEL8K-R646-SAMPLES.csv) retain',
 'every original nanosecond value;16 are measured and8 are declared warmups.',
 'All26physical-prefix requests and all full output vectors pass, including',
 '24complete128-ID streams plus the two single-token diagnostic profile outputs.',
 'No sample is dropped, rescaled or selected by timing.','',
 '## Actual inventory, preparation, launches and timing closure','',
 'The bounded read-only GGUF metadata census and every case confirm96 original',
 'F16 HC-up tensors at M10240/K320,6553600bytes each. The model constructor',
 'validates source spans/types and fits sessions/scratch/reserve before allocating',
 '629145600additionalbytes(600MiB). No F32/BF16 narrowing or new quantization.',
 'Both arms prepare96mirrors once/model and keep the original weights resident.',
 'The96format-eligible sources are distinct from94selected consumer calls/chunk;',
 'no claim that all96sources are consumed by this measured route is made.','',
 '| Case | Consumer | Preparation ms, allocation/pack/drain included |','|---|---|---:|']
for z in x['one_time_model_preparation']:lines.append(f"| {z['case']} | {z['consumer']} | {z['preparation_ns']/1e6:.6f} |")
lines+=['',
 'Preparation is model-load cost outside per-request PP/TG; it is disclosed',
 'rather than treated as free. The two separate traces each contain exactly96',
 'GPU packs before the first embedding. No mirror allocation/pack occurs in',
 'forward. Each of four2048chunks has46deferred and48normalized-view consumers:',
 '376native calls in OFF,376panel calls in ON,zero opposite calls,zero panel',
 'calls in ordinary decode. All other prefill counts/geometry and decode counts',
 'match. Actual retirement and all complete outputs pass.','',
 '| Diagnostic profile | Native ms | Panel ms | Delta ms |',
 '|---|---:|---:|---:|']
old,new=review['profiles'];ledger=review['profile_ledgers'][0]
for label,a0,a1 in [('HC up/mix kernel sum',old['target_ns'],new['target_ns']),
 ('All prefill kernel sum',old['prefill']['kernel_ns'],new['prefill']['kernel_ns']),
 ('Prefill device span',old['prefill']['span_ns'],new['prefill']['span_ns']),
 ('GPU pack kernel sum, model preparation',old['GPU_pack_ns'],new['GPU_pack_ns'])]:
 lines.append(f'| {label} | {a0/1e6:.6f} | {a1/1e6:.6f} | {(a1-a0)/1e6:+.6f} |')
assert ledger['closure_residual_ns']==0
lines+=['',
 'The HC kernel sum falls8.142619ms over four chunks; other kernel deltas sum',
 'to+0.799733ms, yielding the complete prefill kernel delta-7.342886ms.',
 'The+0.893093msgap delta closes the device-span delta-6.449793ms exactly.',
 'This is a separate diagnostic pair, not the unprofiled PP speedup or proof',
 'of a cache/TLB/bandwidth/occupancy cause. No hardware ceiling is inferred.',
 f"Observed maxima: CPU{x['observed_temperature_maxima_mC']['k10temp/temp1_input']/1000:.2f}C, GPU{x['observed_temperature_maxima_mC']['amdgpu/temp1_input']/1000:.2f}C; no tuning.",'',
 '## Closure and remaining gate','',
 f"Run`{p['label']}`,planSHA256`{x['plan_sha256']}`.",
 f"All eight commands/review/driver exit0;driver elapsed{x['driver_elapsed_s']:.6f}s.",
 f"StrongSHA256`{v['strong_sha256']}`;",
 f"releaseSHA256`{v['release_sha256']}`at`{release['released_at']}`.",
 'Two external scans verify ownedPID/start/groups absent,KFDempty,unchanged',
 'boot/model metadata and exact release tail. Scans precede CPUreplay; no later',
 'fresh scan is claimed. Owner-waivedleases=[]/ports=[]; no waived operation,',
 'port availability check,peer notice or future grant is claimed.','',
 'Lossless post-retirement archive:1816498bytes;',
 '174artifact hashes are verified using collected files and the pinned local',
 'benchmark binary (excluded from transport and retained on both hosts).',
 '`c02824e095f4983d4be3ac7387d54cb04c53e71ad184b539f93a32c7ecaeb748`.',
 'Original bytes stay local/remotely retained. Raw traces,code images and',
 'archives are excluded from Git. The initial CPU inventory-test syntax error',
 'and source are retained; it preceded any stage and changed no GPU code.',
 'No failed model request occurred.','',
 '- [x] Execute original model,prove actual fit/preparation/launches and outputs.',
 '- [x] Measure both orders/all2K-8Kpoints;retain the small prefill benefit.',
 '- [x] Collect/hash,external retirement,exact unchanged saved CPU replay.',
 '- [ ] Extend this exact candidate to the complete2K-256Kenvelope.',
 '- [ ] Qualify any normal/shared automatic delivery before changing R627.',
 'Overall P05 and the2300PP/37ordinaryAR objective remain open.','',
 '[Bound evidence/result receipt](../../../../../development/validation/qwen-hc-up-panel-model8k-r646-2026-10-31.json).',
 '[Frozen scope](HC-UP-PANEL-MODEL8K-R646-PLAN.md).',
 '[Shared R645 implementation](HC-UP-PANEL-MODEL-INTEGRATION-R645.md).','']
report.write_text('\n'.join(lines))
receipt=dict(schema='lie.qwen.hc-up-panel-model8k.r646.v1',passed=True,GPU_used=True,model_inference=True,
 quality_assessed=False,model_performance_assessed=True,plan_sha256=x['plan_sha256'],results=x,
 source_sha256=p['source_sha256'],frozen_staged_sha256=p['staged_sha256'],
 evidence_sha256={str(f.relative_to(R)):sha(f)for f in [H/'window-plan.json',H/'result.json',H/'verification.json',H/'independent-exact-CPU-replay.json',H/'external-check.json',H/'actual-window-driver-result.json',H/'capture-build-receipt.json',H/'method-checks.json',H/'freeze-checks.json']},
 report_sha256=sha(report),sample_csv_sha256=sha(sample),normal_default_changed=False,selected_normal='R627',
 postprocessors_sha256={str(f.relative_to(R)):sha(f)for f in (H/'analyze-result.py',H/'publish-result.py')},
 all8PPpairs_positive=True,all_original_artifact_hashes_verified=True,exact_CPU_replay=True,
 full256K_model_qualification_open=True,MTP_paused=True,future_grant=False,goal_complete=False)
f=R/'docs/development/validation/qwen-hc-up-panel-model8k-r646-2026-10-31.json';f.write_text(json.dumps(receipt,indent=2)+'\n')
(H/'publication.json').write_text(json.dumps(dict(passed=True,report=str(report.relative_to(R)),receipt=str(f.relative_to(R)),receipt_sha256=sha(f),all24samples_published=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,PP_delta_percent=a['PP_delta_percent']if isinstance(a,dict)and'PP_delta_percent'in a else x['aggregate']['PP_delta_percent'],normal_default_changed=False)))
