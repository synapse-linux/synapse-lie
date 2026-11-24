# SPDX-License-Identifier: MIT
"""Expose the closed complete curve and preserve order/profile counterevidence."""
import datetime
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
result=read(H/'result.json');a=read(H/'analysis.json')
assert result['passed'] and result['actual_GPU_test'] and result['artifact_hashes_verified']==148
assert read(H/'independent-exact-CPU-replay.json')['passed']
assert len(a['per_context'])==128
pp=a['aggregate']['PP'];ar=a['aggregate']['AR'];pairs=a['whole_curve_pair_delta_percent']
assert pp['delta_percent']>0 and all(v>0 for v in pairs['PP'].values())
assert all(x['PP_delta_percent']>0 for x in a['per_context'])
decision=result['decision']
decision.update(prefill_candidate_accepted_for_normal_delivery=True,
    normal_delivery_integration_pending=True,
    acceptance_basis='Same ordered math/original values,complete operator numerical qualification,all128model means positive,both whole-curve PP orders positive,reference IDs exact,unchanged AR dispatch and no resource increase;retain observed control drift and contrary profiled timings.',
    quantitative_gain_not_fully_attributed=True,
    default_promotion_not_claimed=True)
for path in (H/'result.json',R/'docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json'):
    data=read(path);data['decision']=decision;path.write_text(json.dumps(data,indent=2)+'\n')
(H/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
paragraph=(f"Complete2K–256K ABBA model comparison passes all8commands,148hashes,exact saved CPU replay and two external scans. "
    f"PP{pp['control_tps']:.3f}to{pp['candidate_tps']:.3f}tok/s({pp['delta_percent']:+.6f}%);"
    f"AR{ar['control_tps']:.5f}to{ar['candidate_tps']:.5f}({ar['delta_percent']:+.6f}%,unchanged dispatch). "
    "All128PPcontext means improve;101are positive in both pairs. "
    f"PP whole-curve order changes{pairs['PP']['a']:+.6f}/{pairs['PP']['b']:+.6f}%. "
    "Control-b drift is retained;the single profiled pair moves the other way. No whole gain is causally attributed to the target kernel.")
readme=R/'README.md';text=readme.read_text()
intro='''The [actual R623 full 256K comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL256K-R623.md)
has completed: all 128 context means and all 768 warmup/measured samples are
published. PP aggregate is **1380.090 to 1388.938 tok/s (+0.641131%)**; both
whole-curve order pairs improve and all 128 PP means rise. Ordinary AR is
26.57920 to 26.58591 tok/s (+0.025254%, unchanged decode dispatch). All eight
commands, 148 hashes, exact saved CPU replay and two external scans pass.
Control-b drift and contrary profiled timings remain explicit. The prefill
candidate is retained for normal shared-core delivery; that integration is
pending, so R584 is still selected. MTP paused. R626 may now request fresh
admission for its prepared complete HC operator test; no GPU work remains.

'''
text=text.replace('# Synapse LIE\n\n','# Synapse LIE\n\n'+intro,1)
old='''At the 2026-10-30 17:24 UTC checkpoint, R623 has completed both 256K profiles,
both warmups and control-a; candidate-a is running. Its final long-context
result is pending.'''
assert old in text
text=text.replace(old,'R623 now has complete verified 256K results above.')
text=text.replace('No R626 GPU run,\nloaded-module capture or speed result is claimed; R623 remains the active scope.',
    'No R626 GPU run,\nloaded-module capture or speed result is claimed; its R623 predecessor is now closed.')
text=text.replace('R623 remains the sole live GPU scope; R584 selected, MTP paused.',
    'R623 was the sole live scope at that preparation checkpoint. R584 selected, MTP paused.')
text=text.replace('qualified. R623 remains the only live GPU scope;no default or precision change.',
    'qualified by that intake. Its then-active R623 scope is now closed;no default or precision change.')
old='''is actually admitted and running on `.157`,using the same R622binary OFF/ON.
All128context frontiers are declared,with PP2048/chunk2048/TG128,C1AR,noMTP,
cacheoff;206method refusals and21fresh-state controls pass. This is a live
comparison,not a long-context performance result. R584selected,MTPpaused.'''
assert old in text
text=text.replace(old,'''has completed on `.157`, using the same R622 binary OFF/ON. Every declared
frontier verifies under PP2048/chunk2048/TG128,C1AR,noMTP,cacheoff. Full results
and the complete sample/order ledger are linked above. R584 selected,MTP paused.''')
readme.write_text(text)
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text()
start=text.index('## Latest test checkpoint:');end=text.index('## Experiment history',start)
new='''## Latest completed GPU checkpoint: R623, 2026-10-30

**R623 full 2K–256K comparison is complete.** All eight model commands, 148
artifact hashes, exact saved CPU replay and two external scans pass. All 128
context means and all 768 unprofiled samples are published; no sample is dropped.

| Phase | Control tok/s | Candidate tok/s | Change | Order a | Order b |
|---|---:|---:|---:|---:|---:|
| PP | 1380.089880 | 1388.938060 | +0.641131% | +0.098363% | +1.184540% |
| AR | 26.579199 | 26.585912 | +0.025254% | -0.052979% | +0.103479% |

All 128 PP means improve; 101 improve in both pairs. Control-b is slower than
control-a (1373.489 vs1386.755 PP), while the two candidate curves are
1388.119/1389.758. The complete instrumented pair instead has target+52.994ms,
kernel+4717.351ms and span+4730.125ms. Both forms of counterevidence remain;
this does not establish the size or resource cause of a kernel-specific gain.
AR dispatch is unchanged; its measured delta is a guard, not a decode gain.

[Every 256K context and sample](SSM-LDS-COLOUR-MODEL256K-R623.md).
R621 component and R622 short-model results remain below. R624 is analysis.
R625 and R626 have actual CPU/static/reader tests but no HC-buffer GPU result
yet. The small prefill positive is accepted for normal shared-core delivery;
integration remains pending, so R584 stays selected and MTP paused.

'''
text=text[:start]+new+text[end:]
text=text.replace('R623 is the admitted full256K follow-up,currently live;it has no completed long\nresult yet and does not replace the R622measurements with an extrapolation.',
    'R623 is the completed full256K follow-up;its full measured curve is published\nwithout replacing R622 with extrapolated values.')
row=next(x for x in text.splitlines() if x.startswith('| R623 same binary,'))
text=text.replace(row,'| R623 same binary,full2K–256K follow-up | All8commands/review/148hashes/exact CPUreplay/two external scans pass;all128contexts/768samples published | PP1380.090to1388.938(+0.641131%);AR+0.025254% unchanged dispatch;128PPmeans/101both pairs positive | GPUscope closed;control drift/profile counterevidence retained;normal prefill integration pending |',1)
text=text.replace('R623 remains sole live GPU scope','R623 was then the sole live GPU scope')
text=text.replace('R623 remains the only\nactive GPU scope','R623 was then the only\nactive GPU scope')
index.write_text(text)
progress=R/'docs/PROGRESS.md'
entry='## 2026-10-30 — R623 full256K GPU comparison closed and replayed\n\n'+paragraph+'\n\n'
entry+='''All physical prefixes and full128-token reference streams pass. This is
not a Terminal Bench quality gate; original Q8/F16/F32 values and ordered math
stay unchanged. The phase-limited prefill candidate is accepted for normal
shared-core delivery without a minimum gain floor; actual integration/default
promotion is still pending. R584selected,MTPpaused. R626 is locally ready for
one separate complete-operator scope after fresh live admission; no own GPU
job remains. CPU/GPU peaks88.25/85C,CPU limit100C. Owner-waived leases/ports
remain empty and no waived check is claimed.

[All128 measured contexts, all768 samples and signed profile closure](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL256K-R623.md).

'''
progress.write_text(entry+progress.read_text())
report=D/'SSM-LDS-COLOUR-MODEL256K-R623.md';text=report.read_text()
text=text.replace('# SSM LDS layout: actual original-model full256K comparison R623\n',
    '# SSM LDS layout: actual original-model full256K comparison R623\n\nThe positive prefill candidate is accepted for normal shared-core delivery; integration is pending and no default promotion is claimed.\n',1)
text+='''
Direct test evidence:

- [148 collected hashes and external closure](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r623-ssm-lds-colour-model256k/verification.json).
- [Exact saved CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r623-ssm-lds-colour-model256k/independent-exact-CPU-replay.json).
- [Actual driver exit and bounded duration](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r623-ssm-lds-colour-model256k/actual-window-driver-result.json).
'''
report.write_text(text)
for name in ('HC-DOWN-BUFFER-PREPARATION-R625.md','HC-DOWN-BUFFER-QUALIFIER-R626.md'):
    file=D/name;text=file.read_text()
    text=text.replace('R623 remains the sole active\nGPU workload;', 'R623 was the sole active\nGPU workload at this preparation checkpoint;')
    text=text.replace('R623 remains the only admitted GPU scope;',
        'R623 was the only admitted scope at this preparation checkpoint;')
    file.write_text(text)
state=read(E/'CURRENT.json');assert state['active_runtime'] is None and state['latest_release']['label']==result['label']
state['r623']['decision']=decision
state['normal_delivery_pending']=dict(candidate='R623 K32-dependent SSM LDS layout',
    phase='ordinary_prefill',accepted_from_complete_model_curve=True,
    algorithm_arithmetic_or_model_precision_changed=False,
    remaining='Normal shared-core kernel-plan/source/build integration with exact numerical-module preservation and actual selected-path verification.')
state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(published=True,full128_contexts=True,all768_samples=True,
    PP=pp,AR=ar,small_prefill_positive_retained=True,normal_delivery_pending=True,scope_closed=True)))
