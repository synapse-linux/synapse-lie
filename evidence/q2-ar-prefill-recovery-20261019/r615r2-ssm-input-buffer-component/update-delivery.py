# SPDX-License-Identifier: MIT
"""Close the exact input-buffer qualification item with its actual timing negative."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
r=json.loads((H/'result.json').read_bytes());assert r['passed']and r['artifact_hashes_verified']==34
p=R/'README.md';s=p.read_text();start=s.index('The [latest experiment test table]');end=s.index('The [complete full256K SSM coefficient comparison R612]')
s=s[:start]+'''The [latest experiment test table](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
now includes actual GPU results for both latest candidates. R612 completes all
128context points through256K. [R615-r2 input-buffer qualification](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-BUFFER-COMPONENT-R615-R2.md)
passes full arrays/FP64/history/tails/changed graphs and exact loaded image,
but increases complete-operator latency4.837063to4.897524ms(+1.249947%). All
six measured pairs and both orders lose;the candidate stays private OFF,with
no unchanged model retry.34hashes/exact remote CPUreplay/two external scans
pass. An initial TCP connect failure was pre-admission and remains retained.
R584 stays selected,MTPpaused;no owned GPU work remains after these scopes.

'''+s[end:];p.write_text(s)
summary=f'''## 2026-10-30 — R615-r2 closes R614 actual GPU numerical/timing gate

The first R615 attempt exits255 at SSH TCP connection timeout before any remote
execution. Readback verifies its directory/admission absent,unchanged boot,
empty KFD and exact R612 release tail. No stage/GPU work from that attempt.
The separately frozen r2 keeps the identical binary/object/input/protocol;
60method/20fresh-state controls pass again,then runtime admission succeeds.

Actual fixture/frozen review/driver0;34hashes(33local),exact saved remote full-
array CPU replay and two external retirement scans pass.22complete array pairs
are bit-exact,44FP64 witnesses/history/tails/guards and all22corrupted-array
controls pass.3replays refresh activations and122880F32 coefficients;48timed
full-array comparisons pass. Full loaded26-function image/160byte ABI/native
geometry verify. No numerical recompilation,new precision loss or model run.

Complete operator4.837063to4.897524ms,+1.249947%latency,0/6favorable pairs.
Both order strata lose(+1.036670/+1.463156%). Keep this exact private variant
OFF;no unchanged model retry. The result does not veto all buffer algorithms.
R584selected,MTPpaused;source-stage intake remains for the larger objective.
Strong `{r['strong_sha256']}`;release `{r['release_sha256']}`,
released `{r['released_at']}`. CPU/GPU{r['CPU_peak_C']:.3f}/{r['GPU_peak_C']:.3f}C,
CPU100C. Leases/ports waived/empty,no waived check or futuregrant. No own GPUjob
remains;no broad P01/P05/E/F or2300PP/37AR completion claim.
[Every timing sample](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-BUFFER-COMPONENT-R615-R2.md).

'''
p=R/'docs/PROGRESS.md';p.write_text(summary+p.read_text())
p=R/'docs/COORDINATION.md';p.write_text(p.read_text()+f'''
### R615 attempt withdrawn pre-admission; R615-r2 FINE — 2026-10-30

Original plan49fd60e8 exits255 on SSH TCP connect timeout;zero remote output.
Read-only readback proves its run/admission absent,unchanged boot/R612 registry
release and KFDempty. No remote original R615 stage/job/FD/lease/waiter/grant.
Its frozen plan,local exits and readback remain retained,not relabeled success.

Distinct run `{r['run']}`,plan SHA256 `{r['plan_sha256']}`,
uses identical compiled numerical object/binary and bounds. Fresh predecessor/
boot/registry/KFD/model-stat/resources pass,then actual one-fixture admission.
Fixture/preflight/review/driver0;34hashes,exact saved remote CPU replay and two
external scans pass. Strong `{r['strong_sha256']}`;
release `{r['release_sha256']}`,released `{r['released_at']}`.
Owned PID/start/groups absent,KFDempty,model-stat/boot/registry links exact.
Scans precede CPU replay;no later scan claimed. Leases=[],ports=[] under owner
waiver,no waived check claimed. No own job/FD/lease/waiter/reservation/futuregrant
remains. Numerical gate passes but latency+1.249947%,all6pairs lose;privateOFF.
No model inference/build/install/tuning/conversion/cleanup or new quality claim.
Any later GPUwork needs a fresh bounded scope/live checks;R584selected,MTPpaused.
''')
p=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=p.read_text()
s=s.replace('### 2026-10-30 — R614 private input-address preparation; GPU gates open','### 2026-10-30 — R614 private input-address preparation; R615-r2 gate closed')
s=s.replace('- [ ] After R612 closes and releases, qualify actual GPU input refresh, changed\n  graph replays, full arrays, FP64/history/tails and loaded image for R614.',
'- [x] R615-r2 qualifies actual GPU input refresh,changed graph replays,full\n  arrays,FP64/history/tails and exact loaded image after R612 closure.')
s=s.replace('- [ ] Measure complete-operator latency; connect and measure the original model\n  only if the numerical/component evidence justifies it. No new GPU scope yet.',
'- [x] Measure complete-operator latency:+1.249947%,all6pairs lose. Keep private\n  OFF;the condition for an unchanged original-model trial is not met.')
s=s.replace('- [ ] Verify completed R612 closure/replay, then freeze R615 against its actual\n  fresh release and live device state. No R615 admission yet.',
'- [x] Verify R612 closure/replay and fresh live state. Initial frozen R615\n  fails before SSH/admission;prove absence,retain it and freeze distinct r2.')
s=s.replace('- [ ] Run full arrays/history/tails/changed activation and coefficient replays,\n  actual loaded image and complete-operator timings. This closes R614\'s pending\n  GPU gate only when actual results pass; no model/default is inferred.',
'- [x] R615-r2 runs full arrays/history/tails/changed input/coefficient replays,\n  loaded image and complete-operator timings.34hashes/exact CPUreplay/two external\n  scans pass;numerical gate closes,timing negative/privateOFF,no model/default.')
s+='''\n[Actual R615-r2 result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-INPUT-BUFFER-COMPONENT-R615-R2.md).
The input-address instance is closed as negative evidence. Broader P01/P05 and
2300PP/37AR remain open;next inspect current dominant fixed/routed family cost
and historical prepared-operand/HC evidence,without another unchanged retry.
''';p.write_text(s)
p=D/'LATEST-EXPERIMENT-TESTS.md';s=p.read_text().replace('Snapshot 2026-10-30, R612 complete closure/replay verified.','Snapshot 2026-10-30, R612 and R615-r2 complete closure/replay verified.')
s=s.replace('| R614 F16 activation buffer addressing | Not run on GPU | No performance claim | Five CPU/sanitizer tests and four HIP compile-time refusals pass; GPU numerical/timing gates pending |',
'| R614 F16 activation buffer addressing | Actual GPU qualification completed by R615-r2 | See R615-r2 below | Numerical pass,timing negative;private OFF |')
start=s.index('| R615 complete qualifier for R614 |');end=s.index('\n',start)
s=s[:start]+'| R615-r2 complete qualifier for R614 | Full arrays/FP64/history/tails/changed graphs/module pass;34hashes/exact CPUreplay/two external scans pass | 4.837063 to4.897524ms,+1.249947%latency;0/6pairs improve | Complete;privateOFF,no unchanged model retry |'+s[end:]
start=s.index('The R614 numerical object is linked into R615')
s=s[:start]+'''R614 now has the [actual R615-r2 GPU result](SSM-INPUT-BUFFER-COMPONENT-R615-R2.md).
The initial R615 attempt failed TCP connection before remote execution and is
retained separately. R2 uses the same immutable object/binary and passes all
numerical gates,then loses all6 timing pairs. No model/default follows. No own
GPUjob remains after verified release;R584selected,MTPpaused.
''';p.write_text(s)
print(json.dumps(dict(delivered=True,actual_GPU_negative_retained=True,normal_selected='R584')))
