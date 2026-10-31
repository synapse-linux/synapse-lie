# SPDX-License-Identifier: MIT
"""Publish the measured origin discriminator; retain negative model evidence."""
import json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
x=read(H/'result.json');assert x['passed']and x['exact_full_saved_CPU_replay']
report='OUTPUT-ALLOCATION-ORIGIN-R688.md';relative=str((D/report).relative_to(R))
for source,suffix in[('samples.csv','SAMPLES'),('orders.csv','ORDERS')]:
 shutil.copyfile(H/source,D/('OUTPUT-ALLOCATION-ORIGIN-R688-'+suffix+'.csv'))
rows='\n'.join('| '+c['case']+' | '+f"{c['native_ms']:.9f} | {c['candidate_ms']:.9f} | {c['latency_delta_percent']:+.6f}% | {c['faster_pairs']}/12 |"for c in x['comparisons'])
totals='\n'.join('| '+origin+' | '+f"{c['native_ms']:.9f} | {c['candidate_ms']:.9f} | {c['latency_delta_percent']:+.6f}% | {c['faster_pairs']}/24 |"for origin,c in x['by_origin'].items())
body=f'''<!-- SPDX-License-Identifier: MIT -->
# R688: actual allocation-origin discriminator for the complete-tile output

Decision: **{x['decision']}**. Normal R654 and the private model OFF decision
remain unchanged. R685's original-model PP regression remains the model
counterevidence; these are complete synthetic operator timings, not new PP/TG.

| Allocation case | Native ms/call | Complete-tile ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
{rows}

| Origin, two cases pooled | Native ms/call | Complete-tile ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
{totals}

Allocation cases run guarded/aligned/aligned/guarded. Each case retains both
kernel-first orders, two predeclared warmup pairs and twelve measured pairs;
all56 pairs and eight order strata are published. Each event contains48 calls
over three distinct banks, after equal500ms idle and192 conditioning calls.
These are repeated component graph executions, not independent model requests.
No sample removal, gain floor, context fitting or benchmark protocol change.

## Why this diagnostic exists

R683's complete-tile operator improves3.165927%, but R685 measures model
PP2048/TG128 through8K at1617.580→1614.767 tok/s. R685's target profile increases
7.155984ms; remaining35 calls also regress in all four chunks, not just the
first dispatch. Counts, full normalized prefill sequences and selected images
are verified. This diagnosis is not replaced by a synthetic speed prediction.

The old numerical fixture places16 guard elements before each payload. Its
actual captured graph pointers have W/X/Y residues32/32/64 modulo256. The
model source passes the SSM-output weight allocation and GDN/output buffers
without these fixture prefixes. Actual model pointer residues have not been
captured; hipMalloc origin alone is not a runtime pointer observation.

R686 changes only the device allocation view. It retains the original owned
base for release, requests255 extra bytes per allocation, and chooses the
interior view so each payload starts at a multiple of256. All original16-element
guards, 0/2/14-byte numerical weight phases, host generators, logical data,
oracle/archive code and timing loops remain exact. The two allocation-view
edits are reversible. No tensor repacking, new quantization, F16 narrowing,
K16-order change, kernel recompilation, retile or barrier change occurs.

All four sequences of84 complete output pairs are identical. Encoded source
and FP64 witness archives are identical across all four cases. The actual
32 graph loans verify their declared residue tuples; graph frames remain the
qualified twelve/native versus three/private arguments. Both exact loaded
images and function hashes match the saved R682/R683 object. The whole model
is not executing in this fixture; actual producers, values, stream cadence,
module working set and hardware cache transactions are separate questions.

{x['next']}

## Verification and preserved pre-admission failure

R686 passes three CTests including ASan/UBSan/LSan allocation bounds and
composer tests:5120 valid views/eight sticky refusals per mode, plus three
composition-drift refusals. The exact numerical object is linked, not rebuilt.
R688 passes49 method controls,17 fresh-state controls,54 wrong-origin reader
controls and the actual preflight-block test. R687's stale third filename is
reproduced and rejected; both current preflight loops derive from component
binaries. Other ownership helper bodies remain intact.

R687 exited1 before admission after staging, with no GPU command or registry
event. Its original frozen files and strong failure are preserved; two external
checks verify unchanged registry/model and no owned process/KFD. There is no
R687 release receipt or claim. The R688 plan is a fresh scope pinned to the
still-current R685 release, not a restart after an observation timeout.

All four R688 fixture commands, both masked preflights, frozen reviewer and
original driver exit0. All336 complete pairs/5376 FP64 witnesses/12 graphs/
240 graph arguments pass, including native fallback rows. All
{x['artifact_hashes_verified']} hashes, full saved-array CPU replay and two
independent external retirement scans pass. Full arrays remain remotely
retained, with their digests; build binaries and array archives are not in Git.
No model/task-quality, concurrency, HTTP, MTP or256K qualification is inferred.

Driver elapsed{x['original_driver_elapsed_s']:.3f}s. Sampled sensor peaks:
`{json.dumps(x['peaks_C'],sort_keys=True)}`. CPU bound100C. Strong/release match
the exact registry links; owned PID/start/groups absent, KFD empty, boot/model
metadata unchanged. External scans precede CPU replay; no later scan or waived
lock/port operation claimed. Waived leases=[]/ports=[]; no owned GPU job,
lease, waiter, reservation or future grant. No remote build/install/tuning,
model hash/conversion, foreign cleanup or deployment.

Numerical provenance is the existing independently pinned MIT Gufo projection
port at f783fedb9bea2ec7de941f6da4e02f4a4596b29e. New allocation/fixture glue
is first-party MIT. Existing licenses and arithmetic body are preserved.

Plan `{x['plan_sha256']}`.
Strong `{x['strong_sha256']}`.
Release `{x['release_sha256']}` at `{x['released_at']}`.

[Every sample](OUTPUT-ALLOCATION-ORIGIN-R688-SAMPLES.csv).
[Every kernel-order stratum](OUTPUT-ALLOCATION-ORIGIN-R688-ORDERS.csv).
[R685 model result](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md).
[R683 isolated result](OUTPUT-FIXED-R683.md).
'''
(D/report).write_text(body)
(R/'docs/development/validation/qwen-output-origin-r688-2026-10-31.json').write_text(json.dumps(x,indent=2)+'\n')
current=read(E/'CURRENT.json')
receipt=dict(label='lie-output-origin-20261031-r688',plan_sha256=x['plan_sha256'],
 strong_sha256=x['strong_sha256'],release_sha256=x['release_sha256'],released_at=x['released_at'],
 passed=True,actual_exit_code=0,artifact_hashes_verified=x['artifact_hashes_verified'],
 external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False,status=x['decision'])
for key in['latest_release','latest_remote_window','latest_actual_release','latest_window']:current[key]=receipt
current['latest_completed_block']='R686 allocation-only fixture/three CPU tests;R687 unadmitted failure retained;R688 actual GPU four comparisons/336 pairs/5376FP64/images/replay/retirement pass. '+x['decision']
current['next']=current['next_action']=x['next'];current['owned_gpu_work_remaining']=False
current['latest_result_commit_reference']='Git history for OUTPUT-ALLOCATION-ORIGIN-R688.md; CURRENT cannot bind its own commit hash.'
current['latest_operator_qualification']=dict(label='R688',report=relative,passed=True,model_PP_TG_measured=False)
current['latest_local_preparation']=dict(label='R686',path=str((E/'r686-output-origin-preparation/build-result.json').relative_to(R)),passed=True,CPU_CTests=3,GPU_used=False)
current['latest_test_visibility']['operator']=relative
(E/'CURRENT.json').write_text(json.dumps(current,indent=2)+'\n')
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text().replace('[latest GPU operator timings](OUTPUT-FIXED-R683.md).','[latest GPU operator timings](OUTPUT-ALLOCATION-ORIGIN-R688.md).')
needle='| R685 actual complete-tile model |'
assert needle in text
if '| R688 allocation-origin GPU |'not in text:
 text=text.replace(needle,'''| R688 allocation-origin GPU |3 inherited preparation CTests/sanitizers;49 method/17 fresh-state/54 reader controls;actual preflight regression test|Four synthetic comparisons/review/driver0;336 pairs/5376 FP64/12 graphs/240 arguments, all hashes/replay/two scans pass|Actual origin discriminator; no new model PP/TG or default selection. [Every comparison and sample](OUTPUT-ALLOCATION-ORIGIN-R688.md)|
| R687 original origin attempt |Frozen input/source/real exit1 and independent failure verification|Stopped before admission after staging at stale third preflight filename;GPU commands0,registry unchanged|No timing;actual failure retained and rejected by R688 CPU test|
| R686 allocation-view preparation |Three CPU/sanitizer/composer CTests,exact saved numerical object/image|Actual follow-up is R688;R686 itself is CPU/host build only|No model/default change|
'''+needle,1)
index.write_text(text)
def prepend(path,text,marker):
 old=path.read_text()
 if marker not in old:path.write_text(text+'\n'+old)
prepend(R/'docs/PROGRESS.md',f'''## 2026-10-31 — R686/R687/R688 actual allocation-origin reconciliation

R686 changes only the device allocation view over the exact saved R682/R683
numerical object. Three CPU/sanitizer/composition tests pass. R687 preserves
an unadmitted stale-third-preflight failure with zero GPU commands; registry
unchanged and two external checks pass. R688 derives preflights from declared
binaries, and executes/rejects the real old block in its CPU regression test.

Four actual guarded/aligned/aligned/guarded GPU cases and review/driver0.
336 full pairs,5376 FP64,12 graphs/240 arguments, all hashes/exact saved CPU
replay/two scans pass. All four output sequences and encoded sources identical;
actual origins verified. Decision: {x['decision']}.
NormalR654/private modelOFF retained; no new PP/TG/quality or hardware cause.
{x['next']}
[All rates and raw samples]({relative.removeprefix('docs/')}).
''','R686/R687/R688 actual allocation-origin')
prepend(R/'docs/COORDINATION.md',f'''## 2026-10-31 — R688 actual origin FINE

Plan `{x['plan_sha256']}`. Four fixtures/preflights/reviewer/driver0;
{x['artifact_hashes_verified']} hashes, exact full-array CPU replay and two external scans pass.
Strong `{x['strong_sha256']}`;
release `{x['release_sha256']}` at `{x['released_at']}`.
Owned PID/start/groups absent,KFD empty,unchanged boot/model and exact registry
links. External scans precede CPU replay; no later scan or waived operation
claimed. Owner-waived leases=[]/ports=[]; no owned job,lease,waiter,reservation
or future grant. NormalR654/private modelOFF retained. New GPU work requires
fresh plan/live gates;no remote cleanup or automatic future scope.
''','R688 actual origin FINE')
roadmap=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';text=roadmap.read_text()
needle='- [ ] Reconcile actual producer/operand/stream conditions with the isolated\n'
assert needle in text
if '- [x] R686 allocation-origin'not in text:
 text=text.replace(needle,'''- [x] R686 allocation-origin fixture:exact numerical image/three CPU tests;
      R687 pre-admission missing-file failure preserved,zero GPU commands.
- [x] R688 actual guarded/aligned/aligned/guarded discriminator,336 full
      pairs/5376 FP64/12 graphs/all hashes/saved CPU replay/two scans pass.
      All four outputs/sources identical;actual graph origins verified.
      Private model remains OFF;this component test supplies no new PP/TG.
'''+needle,1)
roadmap.write_text(text)
print(json.dumps(dict(published=True,decision=x['decision'],new_model_rate_claimed=False,normal_changed=False)))
