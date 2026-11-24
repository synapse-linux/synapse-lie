# SPDX-License-Identifier: MIT
"""Reconcile the actual GPU result without closing the broader optimization work."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
r=json.loads((H/'result.json').read_text());assert r['passed']and r['actual_GPU_test']and not r['normal_default_changed']
report='SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md'
link='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report
f=R/'README.md';s=f.read_text();at=s.index('The [latest experiment test table]')
s=s[:at]+f'''The [actual current-buffer token-reuse comparison R616]({link})
completes the next GPU experiment:original values/full-array numerics pass,
but complete-operator latency4.852518to5.219832ms(+7.569564%) loses all6pairs.
The private candidate stays OFF;R584selected and MTPpaused.34hashes,exact saved
CPU replay and two external retirement scans pass. This is an operator test,
not model PP/TG. No unchanged model retry or default promotion follows.

'''+s[at:];f.write_text(s)
f=R/'docs/PROGRESS.md';f.write_text(f'''## 2026-10-30 — R616 selected-buffer token-reuse source and GPU block closed

One materially new current-buffer Q8 token-reuse instance changes BM256/BN128,
8wave32 toBM256/BN256,16wave32 with the full native160byte ABI. The same
canonical body retains original Q8/F16/F32 values,K16 order,convolution/history/
tails and two retired transpose cohorts. No new precision loss or global mirror.
All25 native functions/full metadata stay byte-exact. Logical repeated weight
payload halves;LDS48to64KiB is charged,not assumed faster. Historical global-
parent token-reuse negatives remain separate from this current-buffer result.

6entry/coordinate/graph CPU/sanitizer tests,11shared qualifier tests,7wrong-HIP
instantiations,60method and20fresh-state negatives pass. Actual GPU fixture,
preflight,frozen review and owned driver exit0.22full arrays bit-exact,44FP64,
22corrupted-array controls,3changed activation/coefficient graph replays and
48timed full-array comparisons pass. Actual26function module/full160byte ABI/
projection grids16x64to8x64 and blocks256to512 verify. Numerical object reused.

Complete operator4.852518to5.219832ms,+7.569564%latency,0/6pairs improve;
parent-first+7.070119%,candidate-first+8.071867%. PrivateOFF;no unchanged model
retry. No occupancy/stall/physical-bandwidth cause is inferred from ISA counts.
34hashes(33local),exact saved remote full-array CPUreplay and two external
retirement scans pass. Strong`{r['strong_sha256']}`;
release`{r['release_sha256']}`,at`{r['released_at']}`.
CPU/GPU{r['CPU_peak_C']:.3f}/{r['GPU_peak_C']:.3f}C,CPU100C. Waived leases/ports
empty,no waived check or futuregrant. No own GPUjob remains,R584selected,
MTPpaused;broader P01/P05/E/F and2300PP/37AR remain open.
[Every sample](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report}).

'''+f.read_text())
f=R/'docs/COORDINATION.md';f.write_text(f.read_text()+f'''
### R616 FINE current-buffer token-reuse scope — 2026-10-30

Run`{r['run']}`,plan`{r['plan_sha256']}` completes its one frozen
synthetic fixture,preflight,frozen independent review and owned driver0.
34hashes(33local),exact saved remote full-array CPUreplay and two external
retirement scans pass. Strong`{r['strong_sha256']}`;
release`{r['release_sha256']}`,released`{r['released_at']}`.
Owned PID/start/groups absent,KFDempty,boot/model-stat/registry links exact;
scans precede CPU replay,no later scan claimed. Leases=[],ports=[]under owner
waiver;no waived check or futuregrant. CPU/GPU{r['CPU_peak_C']:.3f}/{r['GPU_peak_C']:.3f}C,
CPU100C. No model inference,remote build/install/tuning/conversion/foreign
cleanup. Numerical gate passes but all6timing pairs regress+7.569564%aggregate;
privateOFF,R584selected,MTPpaused. No own job/FD/lease/waiter/reservation remains.
Any subsequent GPUscope needs a fresh bounded freeze/live admission.
''')
f=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';f.write_text(f.read_text()+f'''
### 2026-10-30 — R616 selected-buffer token-reuse block complete

- [x] Use measured R606 costs and R613 payload arithmetic;retain older global-
  parent negatives and their review failures as scoped counterevidence.
- [x] Add explicit private512-lane Q8 ownership/full160byte ABI to the single
  canonical body,without changing any native function or accepted default.
- [x] Prove original Q8 block/input/output/tail ownership,entry/graph refusals,
  sticky errors and ASan/UBSan.17focused tests,7wrong HIP envelopes pass.
- [x] Freeze fresh R615-r2 predecessor/live state;run complete actual GPU arrays,
  FP64/history/tails/changed graphs/loaded module and operator timing.
- [x] Verify34hashes/exact saved CPUreplay/two external scans/strong release.
- [x] Record timing negative:+7.569564%,0/6favorable,bothorders slower. Keep this
  concrete candidate privateOFF;no unchanged model retry.
- [ ] Localize selected SSM operand-preparation,WMMA and convolution/transpose
  costs before a further source axis;keep HC/routed attribution in priority.

This closes the concrete R616 experiment only. R584selected,MTPpaused;
P01/P05/E/F and2300PP/37AR remain open.
[Actual result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report}).
''')
f=D/'LATEST-EXPERIMENT-TESTS.md';s=f.read_text().replace('R612 and R615-r2 complete closure/replay verified.','R612,R615-r2 and R616 complete closure/replay verified.')
anchor='| R615-r2 complete qualifier for R614 |';at=s.index('\n',s.index(anchor))+1
s=s[:at]+'| R616 selected-buffer256-token reuse | Actual full arrays/FP64/history/tails/changed graphs/full ABI/module pass;34hashes/exact replay/two scans pass | 4.852518 to5.219832ms,+7.569564%latency;0/6pairs improve | Complete;privateOFF,no unchanged model retry |\n'+s[at:]
s+=f'''\n[R616 complete GPU report]({report}) adds the actual current-buffer token-reuse
comparison. All original array/timing oracles remain;the specific variant is
slower in every measured pair. The original global-parent negatives were not
used as a permanent algorithm veto. No selected-default change follows.
''';f.write_text(s)
print(json.dumps(dict(delivered=True,actual_GPU_result=True,normal_selected='R584',broader_goal_open=True)))
