# SPDX-License-Identifier: MIT
"""Update current summaries from the closed long comparison, never raw artifacts."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
r=json.loads((H/'result.json').read_bytes());a=json.loads((H/'analysis.json').read_bytes())
assert r['passed']and r['artifact_hashes_verified']==148
p=R/'README.md';s=p.read_text()
start=s.index('The [latest experiment test table]');end=s.index('The [actual original-model coefficient-reuse comparison R611]')
s=s[:start]+'''The [latest experiment test table](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md)
separates actual GPU/model measurements from CPU/static preparation. R610,
R611 and the full256K R612 now have completed measurements. R614 input-buffer
addressing is CPU/static qualified; its complete R615 qualifier is built with
11 CPU/sanitizer tests,60 method and20 fresh-state controls passed, but no GPU
admission or numerical/timing result yet. R584 stays selected, MTP paused.

The [complete full256K SSM coefficient comparison R612](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TAP-CACHE-MODEL256K-R612.md)
passes all8 commands,148 hashes, exact saved CPU replay and two external
release scans. Same-binary PP1385.431 to1384.562tok/s(-0.062744%);AR26.56370
to26.61537(+0.194508%) with unchanged AR dispatch. PP loses in both order
pairs; all128 AR means rise, but no causal decode optimization is established.
Keep private: no normal promotion or post-hoc cutoff. Control PP1695.914at2K,
1375.627at128K and1279.250at256K; no old800collapse. Every128context and all768
warmup/measured samples are published. No own GPU job remains after this scope.

'''+s[end:];p.write_text(s)
summary=f'''## 2026-10-30 — R612 full256K original-model comparison closed

All8 commands, per-case checks, frozen review/driver exit0. Both full256K
profiles, two full warmups and four ABBA walks complete. Every128 physical
frontier and all770 model observations/full output IDs pass. Candidate reaches
4608 actual SSM calls; native/other geometry/decode counts and complete loaded
module gates pass.148 hashes and exact saved CPU replay pass; two external
scans verify owned PID/start/groups absent,KFD empty,model-stat/boot/registry.

Matched PP1385.430794 to1384.561526tok/s(-0.062744%),order-0.047439/-0.078055%.
AR26.563698 to26.615366(+0.194508%),order+0.161849/+0.227193%;AR dispatch stays
native.25/128 PP means positive,10 in both pairs;all128 AR means positive.
Retain every positive cell and earlier R610/R611 positives without a gainfloor;
keep this instance private because PP loses in both orders. No causal AR claim,
normal promotion,post-hoc cutoff or unchanged retry. R584selected,MTPpaused.
Control PP1695.914at2K/1375.627at128K/1279.250at256K;old800collapse stays fixed.

The full signed profile closes0 residual:target+733.444927ms,kernels+6018.702986ms,
span+6027.790706ms. This diagnostic counterevidence remains,not throughput or
resource-cause proof. CPU/GPU92.375/85C,CPU100C;driver5695.609s. Owner waivers:
leases=[],ports=[],no waived check claimed. Strong `{r['strong_sha256']}`;
release `{r['release_sha256']}`,released `{r['released_at']}`.
No own GPUjob/futuregrant remains. Next separate R615 exact-object synthetic
qualification,then evidence-driven source work;2300PP/37AR and E/F remain open.
[All128 contexts and768 samples](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TAP-CACHE-MODEL256K-R612.md).

'''
p=R/'docs/PROGRESS.md';p.write_text(summary+p.read_text())
p=R/'docs/COORDINATION.md';s=p.read_text()+f'''
### R612 FINE — full256K scope closed and independently replayed

All8 commands/preflights/frozen review/driver0;148 collected artifact hashes,
exact saved local CPU replay and two external scans pass. Strong
`{r['strong_sha256']}`;release
`{r['release_sha256']}`,released `{r['released_at']}`.
Owned PID/start/groups absent,KFD empty,model-stat/boot/registry links exact.
External scans precede CPU replay;no post-replay scan is claimed. Leases=[] and
ports=[] under owner waiver;no waived check claimed. No remaining own job/FD/
lease/waiter/reservation/futuregrant. R584selected,MTPpaused. Actual full curve
is PP-0.062744% and AR+0.194508%,unchanged AR dispatch;candidate remains private.
R615 may now perform its fresh local/predecessor/live barrier and freeze only
against this actual release. No R615 stage/admission is implied by this FINE.
''';p.write_text(s)
p=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=p.read_text()
s=s.replace('### 2026-10-30 — R612 long-context gate active','### 2026-10-30 — R612 long-context comparison complete')
s=s.replace('- [ ] Complete the four measured full ABBA walks; control-a passed, candidate-a\n  is running.','- [x] Complete all four measured full ABBA walks, all exit0.')
s=s.replace('- [ ] Collect all sample/hash/closure/release/external-scan records and replay','- [x] Collect all sample/hash/closure/release/external-scan records and replay',1)
s=s.replace('Active driver session23745, supervisor171231/start76048149. No long result\nor default promotion yet. Keep the existing R584 selection and MTP pause.\nThe R611 small positive and opposite-order counterevidence remain published.',
'''Driver23745 completed0.148 hashes/exact CPU replay/two external scans pass.
PP-0.062744% in both order pairs;AR+0.194508% with unchanged dispatch. Keep
private, R584selected, MTPpaused. All128contexts/768samples are published;earlier
small positives and all counterevidence remain. No unchanged retry/cutoff.
[Result](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-TAP-CACHE-MODEL256K-R612.md).''')
s=s.replace('No new variant or GPU request. All frozen R612 sources remain exact. The live\nR612 full256K test stays on its original driver23745; both profiles and both\nfull warmups have passed. Normal selection R584 and MTP pause remain.',
'''No new variant or GPU request followed this intake. All R612 frozen sources
remain exact; its later complete result is linked above. R584selection and MTP
pause remain unchanged.''')
p.write_text(s)
p=D/'LATEST-EXPERIMENT-TESTS.md';s=p.read_text()
start=s.index('Snapshot ');end=s.index('"CPU/static"')
s=s[:start]+'Snapshot 2026-10-30, R612 complete closure/replay verified.\n'+s[end:]
s=s.replace('| R612 same candidate, original model2K–256K | Both profiles, both full warmups and control-a exit0;candidate-a is running | Four measured full walks not yet complete | Active; no final long result |',
'| R612 same candidate, original model2K–256K | All8 commands/review/replay pass;148 hashes/two external scans pass | PP1385.430794 to1384.561526 (-0.062744%);AR26.563698 to26.615366 (+0.194508%) | Complete;PP loses in both orders,candidate private |')
s=s.replace('pass; waiting for R612 closure |','pass; ready for a fresh R615 freeze/admission |')
start=s.index("R612's one live driver")
s=s[:start]+'''R612's driver23745 is complete. [All128 context means and all768 samples](SSM-TAP-CACHE-MODEL256K-R612.md)
are published.25 PP context means improve,10 in both pairs;all128 AR means rise,
with unchanged AR dispatch. No causal AR claim or default promotion follows.
Control PP at2K/128K/256K is1695.914/1375.627/1279.250;the old800collapse does not
recur. Keep every earlier small positive and current counterexample.

The R614 numerical object is linked into R615's full-array qualifier. R615 is
not yet frozen/admitted and has no GPU numerical/timing result or model/default
admission. It must pass fresh live gates against R612's actual verified release.
R584 remains selected;MTP stays paused.
''';p.write_text(s)
p=R/'third_party/gufo/qwen-ssm-q8-tap-cache-qualification.json';g=json.loads(p.read_bytes())
g['private_full256K_qualification']=dict(receipt='docs/development/validation/qwen-ssm-tap-cache-model256k-2026-10-30.json',
 actual_launch_verified=True,all128_contexts_verified=True,context_through=262144,PP_delta_percent=a['aggregate']['PP']['delta_percent'],
 AR_observed_delta_percent=a['aggregate']['AR']['delta_percent'],AR_dispatch_changed=False,normal_default_changed=False,
 normal_selected='R584',causal_AR_speedup_proven=False)
p.write_text(json.dumps(g,indent=2)+'\n')
print(json.dumps(dict(updated=True,result_scope='actual R612',normal_selected='R584',R615_admitted=False)))
