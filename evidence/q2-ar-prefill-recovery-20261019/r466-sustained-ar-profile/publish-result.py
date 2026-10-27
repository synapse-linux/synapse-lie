# SPDX-License-Identifier: MIT
"""Publish only closed/replayed sustained profiles; never profiler throughput."""
import csv,datetime,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
load=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=load(H/'window-plan.json');v=load(H/'verification.json');replay=load(H/'independent-exact-CPU-replay.json');attribution=load(H/'closed-sustained-attribution.json')
assert v['passed']and v['external_passed']and v['artifact_hashes_verified']==92
assert replay['passed']and replay['saved_review_exactly_reproduced']and attribution['passed']
assert attribution['all512_step_rows']==512 and attribution['unknown_ns']==attribution['unknown_calls']==0
run=H/p['label'];saved=load(run/'independent-review.json');release=load(run/'release.json');external=load(H/'external-check.json')
assert sha(run/'strong-closure.json')==v['strong_sha256']and sha(run/'release.json')==v['release_sha256']
assert external['passed']and len(external['scans'])==2 and external['ports_free']=={}
assert p['leases']==[]and p['lease_policy']=='owner-waived-five-fds'
with(H/'R466-FAMILIES.csv').open()as f:families=list(csv.DictReader(f))
summary=[]
for profile in saved['profiles']:
 steps=profile['steps'];intervals=profile['decode'];between=sum(profile['between_step_gaps_ns'])
 within=sum(s['intervals']['gap_ns']for s in steps)
 assert between+within==intervals['gap_ns']
 assert sum(s['intervals']['kernel_ns']for s in steps)==intervals['kernel_ns']
 summary.append(dict(depth=profile['depth'],candidate=profile['candidate'],steps=128,
  kernel_ms_per_step=intervals['kernel_ns']/1e6/128,
  within_step_gap_ms_per_step=within/1e6/128,
  total_span_ms_per_step=intervals['span_ns']/1e6/128,
  between_step_gap_total_us=between/1000,
  maximum_between_step_gap_us=max(profile['between_step_gaps_ns'])/1000,
  maximum_step_span_ms=max(s['intervals']['span_ns']for s in steps)/1e6,
  chronological_first_span_ms=profile['chronological_first']['span_ns']/1e6,
  model_decode_ns=profile['model_decode_ns'],trace_intervals=intervals))
name='SUSTAINED-AR-PROFILE-R466'
for suffix in ['PHASES','FAMILIES','KERNELS','STEPS']:
 shutil.copyfile(H/('R466-'+suffix+'.csv'),D/(name+'-'+suffix+'.csv'))
text='''<!-- SPDX-License-Identifier: MIT -->
# R466 sustained ordinary-AR cost and HC guard assessment

Four original-Q2 profiles pass: identical R461 binary OFF/ON at8K/254K,
C1/chunk2048/TG128/noMTP,capacity262273/YaRN2,RAM0/liveOFF/SSD0.
All512observed decode steps derive independently from router/MoE counts;
all four128-ID output vectors match the closed native witnesses. Actual
selected HC full images and per-step decode counts/geometry agree.92hashes,
exact unchanged CPU replay and two external retirement scans pass.

These are profiler durations, not new PP/AR throughput measurements. Each
process prefills the full physical prefix; suffix PP2048 results remain R463.

| Depth | Arm | Kernel ms/step | Inside-step gap ms/step | Total traced ms/step | Largest between-step gap us | Largest step ms |
|---:|---|---:|---:|---:|---:|---:|
'''
for x in summary:
 text+=f"| {x['depth']} | {'ON'if x['candidate']else'OFF'} | {x['kernel_ms_per_step']:.6f} | {x['within_step_gap_ms_per_step']:.6f} | {x['total_span_ms_per_step']:.6f} | {x['maximum_between_step_gap_us']:.3f} | {x['maximum_step_span_ms']:.6f} |\n"
text+='''
Inside-step gaps account for the large majority of uncovered intervals.
Token-to-token gaps are only a few microseconds here. This localizes the
intervals; it does not prove whether their internal cause is command delivery,
host work, dependencies or device scheduling. No API/capture/replay trace was
collected. More CPU threads or a handoff rewrite alone have no established gain.

## Actual kernel-family costs, control

| Family | 8K ms/step | 8K kernel share | 254K ms/step | 254K kernel share |
|---|---:|---:|---:|---:|
'''
by_depth={depth:{row['family']:row for row in families if row['phase']=='AR_all_steps'and row['candidate']=='False'and int(row['depth'])==depth}for depth in [8192,260096]}
for family in sorted(set(by_depth[8192])|set(by_depth[260096]),key=lambda n:int(by_depth[8192].get(n,{}).get('kernel_ns',0)),reverse=True):
 vals=[]
 for depth in [8192,260096]:
  row=by_depth[depth].get(family);vals.extend([f"{int(row['kernel_ns'])/1e6/128:.6f}",f"{float(row['share_percent']):.3f}%"]if row else['0','0%'])
 text+='| '+family+' | '+' | '.join(vals)+' |\n'
text+='''
Dense Q8 and complete HC together are about62% of kernel time at8K; the
vocabulary Q8 head adds about8.4%. Keep fixed-path operand/weight delivery
and original formats as primary AR work. Routed work and the context-dependent
attention/indexer costs remain explicit. These are time shares, not measured
DRAM bytes, a bandwidth ceiling, or a forecast that the2300PP/37AR targets follow.

## HC assessment and limits

OFF/ON decode names, per-step geometry and all outputs remain identical.
'''
for ledger in saved['profile_ledgers']:
 delta=ledger['decode']['interval_deltas_ns'];assert ledger['decode']['closure_residual_ns']==0
 text+=f"At{ledger['depth']}, ON minus OFF over128steps is {delta['kernel_ns']/1e6:+.6f}ms kernels, {delta['gap_ns']/1e6:+.6f}ms gaps and {delta['span_ns']/1e6:+.6f}ms span, with exact signed closure.\n"
text+='''
No isolated200ms pause is present in these four traces. This does not identify
the cause of the older R463254K cumulative decode difference. The profiled
small favorable changes do not establish unprofiled AR non-inferiority or
an AR speedup. R463's observed-0.036627% AR, opposing paired signs and every
slow cell remain published unchanged.

The assessment finds no changed ordinary-AR dispatch or repeated adverse
profile signal. Retain the positive R463PP result and advance its prefill-only
normal-delivery work with native fallbacks; do not discard it because it is
small or demand another unchanged full256Kcurve merely to explain one spike.
The selected R420 build remains unchanged until that delivery is built and
qualified. Actual normal delivery is not claimed here. Original-F32 fidelity,
task quality, serving/concurrency and broader targets remain open; MTP stays paused.

## Closure

'''
text+=f"Main driver0 in{load(H/'actual-window-driver-result.json')['elapsed_s']:.3f}s; collection/replay/attribution0. CPU/GPU peaks96.375/85C. Strong `{v['strong_sha256']}`; release `{v['release_sha256']}` at{release['released_at']}.\n"
text+='''
External owned PID/start/groups and KFD are empty in two scans; boot/model
metadata and exact release registry tail match. Ports were not configured or
checked in this CLI-only scope. Standing leases=[]/owner-waived-five-fds;
no waived lock was operated. No owned GPU work or future ownership grant remains.
The R465 pre-admission inventory failure is preserved, not erased by this pass.

[Phases](SUSTAINED-AR-PROFILE-R466-PHASES.csv),
[all families](SUSTAINED-AR-PROFILE-R466-FAMILIES.csv),
[kernel/geometry rows](SUSTAINED-AR-PROFILE-R466-KERNELS.csv),
[all512steps](SUSTAINED-AR-PROFILE-R466-STEPS.csv).
'''
(D/(name+'.md')).write_text(text)
receipt=dict(schema='synapse-lie.sustained-ar-assessment.v1',passed=True,
 plan_sha256=sha(H/'window-plan.json'),source_commit=p['source_commit'],
 verification=v,actual_profiled_steps=512,full_native_output_vectors=4,
 exact_saved_reviewer_reproduced=True,all_step_counts_and_geometry_match=True,
 kernel_family_attribution=attribution,summary=summary,
 ordinary_AR_dispatch_changed=False,unprofiled_AR_speedup_assessed=False,
 unprofiled_AR_noninferiority_proven=False,historical_254K_cause_identified=False,
 HC_prefill_gain_retained=True,HC_prefill_only_normal_delivery_recommended=True,
 normal_default_changed=False,quality_assessed=False,original_F32_fidelity_open=True,
 MTP_optimization_paused=True,broader_targets_open=True,CPU_peak_C=96.375,GPU_peak_C=85,
 source_reader_sha256=sha(H/'attribute-sustained.py'),publisher_sha256=sha(Path(__file__)),
 report=str((D/(name+'.md')).relative_to(R)),report_sha256=sha(D/(name+'.md')),
 published_sha256={str((D/(name+'-'+s+'.csv')).relative_to(R)):sha(D/(name+'-'+s+'.csv'))for s in ['PHASES','FAMILIES','KERNELS','STEPS']},
 leases=[],lease_policy='owner-waived-five-fds',future_grant=False)
(R/'docs/development/validation/qwen-sustained-ar-assessment-2026-10-27.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,steps=512,hashes=92,report=receipt['report'],default_changed=False)))
