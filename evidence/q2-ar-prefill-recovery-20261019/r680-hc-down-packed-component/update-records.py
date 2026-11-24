# SPDX-License-Identifier: MIT
"""Update the existing roadmap and test index after actual GPU/replay closure."""
import hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(H/'result.json');p=read(H/'window-plan.json');v=read(H/'verification.json');root=H/p['label']
assert r['passed']and v['passed']and not r['normal_default_changed']
intake=read(E/'r678-current-fixed-phase-intake/intake.json');price=read(E/'r678-current-fixed-phase-intake/hc-down-byte-price.json')
assert read(E/'r678-current-fixed-phase-intake/verification.json')['passed']
for name in ('families','kernels'):
 shutil.copyfile(E/('r678-current-fixed-phase-intake/'+name+'.csv'),D/('CURRENT-PHASE-COSTS-R678-'+name.upper()+'.csv'))
def phase_table(which):
 rows=[x for x in intake['families']if x['arm']=='OFF'and x['phase']==which]
 return '\n'.join(f"| {x['family']} | {x['ms_per_unit']:.6f} | {x['share_percent']:.4f}% | {x['calls_per_unit']:g} |"for x in rows)
doc='''<!-- SPDX-License-Identifier: MIT -->
# R678: current closed R677 phase attribution and HC source pricing

CPU/read-only re-analysis of both hash-verified closed R677 traces. All194kernel
and58family rows,raw CSV hashes,phase interval totals and signed inventories
verify independently;zero unknown duration. This is not a new GPU/model run or
new PP/TG result. The OFF arm is the current R654 numerical parent with the same
private comparison executable/host residency as R677,not a newly benchmarked
bare normal binary. Preparation,prefill and one actual diagnostic decode step
remain separate. No physical DRAM/occupancy ceiling is assumed.

## OFF prefill per2048-token chunk

| Family | Kernel ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
'''+phase_table('prefill')+'''

The largest single prefill body is Q2down149.389102ms,followed by SSM145.756225ms.
HC is302.357114ms/chunk;HCdown contributes87.671889ms/96calls,6.893663%of
prefill kernel time. HC's source shape/caller is independently priced below;
remaining families need their own byte-pricing evidence before a bandwidth
ranking. Do not restore the older claim that SSM is this trace's largest body.

## OFF decode per actually observed step

| Family | Kernel ms/step | Share | Calls/step |
|---|---:|---:|---:|
'''+phase_table('decode')+'''

The divisor is independently confirmed by one Embed,48routers,36GDN and12dense
attention calls. Do not divide this TG1 diagnostic by TG128 from the separate
throughput commands. Initial verifier's broad AttentionKernel substring also
matched PrepareAttentionKernel and exited1;the saved corrected verifier uses
the exact qualified symbol. Original failed source/log/exit retained.

## Current original-F16 HCdown work

The exact current body and metadata are bound to the R654 image. W320x10240F16
is6553600bytes;X2048x10240F16 is41943040bytes. Grid5x64requests W64times and
X5times:629145600source operand bytes/operator. A64-token grid5x32requests
W32times andX5times:419430400bytes,one-third fewer. These are source requests,
not measured physical memory transactions or a predicted acceleration.

The older64x64/BK128 and160x64/BK128 tests remain negative. New packed LDS
keepsBK256/40stages/all81barriers-per-CTA and the original F16/K16/F32 contract,
with a packed32 control to separate token reuse. [R680 actual complete GPU
test](HC-DOWN-PACKED-R680.md) now closes this proposal:all numerical checks pass,
but native/wide latency+6.089417%and matched/wide+5.137672%;privateOFF. No model
caller or unchanged retry follows. The broader PP/AR goal remains open.

[Every family row](CURRENT-PHASE-COSTS-R678-FAMILIES.csv).
[Every kernel row](CURRENT-PHASE-COSTS-R678-KERNELS.csv).
'''
# Derive the displayed share from the actual closed trace, not a typed constant.
doc=doc.replace('6.893663%',f"{price['full_prefill_operator']['share_percent']:.6f}%")
(D/'CURRENT-PHASE-COSTS-R678.md').write_text(doc)
(E/'r679-hc-down-packed-preparation/result.json').write_text(json.dumps(dict(
 passed=True,CPU_only=True,GPU_used=False,CPU_CTests=8,
 exact_selected_native_function_and_full_metadata=True,source_request_reduction_is_hypothesis=True,
 source=read(E/'r679-hc-down-packed-preparation/ISA-audit.json'),
 subsequent_actual_GPU_gate='R680',normal_default_changed=False),indent=2)+'\n')
(R/'docs/development/validation/qwen-hc-down-packed-preparation-r679-2026-10-31.json').write_bytes((E/'r679-hc-down-packed-preparation/result.json').read_bytes())
# Preserve the numbered roadmap; close only what the current records establish.
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=road.read_text()
old='''- [ ] Reprice the current R677 control's complete Q8/F16/HC work and actual
      callers for a distinct material reduction;the larger PP/AR goal is open.
- [ ] Use that current envelope for a distinct material work/byte reduction;
      do not repeat R668 unchanged or select its favorable order stratum.
      The SSM family and broader2300PP/37ordinaryAR goals remain open;no ceiling
      or global algorithm veto follows from this single negative instance.
'''
new='''- [x] R678 re-attribute all194kernel/58family rows from R677,verify phase
      totals and actual one-step decode divisor;price current original-F16
      HCdown source requests from exact shape/caller. Other families are not
      silently assigned a physical bandwidth ceiling or a finished byte budget.
- [x] R679 implement distinct packed-LDS64x64/BK256 variant plus packed32
      control;canonical arithmetic body reversibly reused,8CPU/sanitizer tests,
      exact current native function/metadata,all65536half patterns,zero spills.
      Old R405/R497 BK128 negatives preserved,not retried unchanged.
- [x] R680 four qualifier CPU/reader/sanitizer CTests,49method controls,actual
      two GPU comparisons/240full pairs/432FP64/336timed arrays/6graphs/64args,
      complete loaded images/53hashes/exactCPUreplay/two external scans pass.
      Complete latency+6.089417%native/+5.137672%matched,0/24fasterpairs and
      both orders slower. All28pairs retained;privateOFF,normalR654unchanged.
- [ ] Complete the remaining current Q8/F16 source-byte and producer/consumer
      accounting and implement a distinct material reduction. Do not repeat
      R668/R680 unchanged or promote solely from lower logical read counts.
      The SSM/HC families and2300PP/37ordinaryAR goals remain open;MTPpaused.
'''
assert s.count(old)==1;s=s.replace(old,new)
# These earlier lines describe completed gates, not current open work.
s=s.replace('no numerical rebuild. Actual model fix verification remains pending.','no numerical rebuild. R677 below completes actual model fix verification.')
road.write_text(s)
brief='''R680 completes a new actual .157 GPU test of packed-LDS HCdown after R678
current attribution and R679 implementation. All240full pairs/432FP64/graphs/
images/53hashes/exact CPU replay/retirement pass. Complete latency regresses
0.731318→0.775851ms(+6.089417%)against normal and+5.137672%against the matched
layout,with zero favorable pair out of24. Keep it private/OFF;normalR654 and
MTP remain unchanged. These are operator timings,not new model PP/TG.
'''
link='benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-PACKED-R680.md'
f=R/'docs/PROGRESS.md';s=f.read_text();f.write_text('## 2026-10-31 — R678/R679/R680 current HC implementation and actual GPU result\n\n'+brief+'\n[Actual tests,every sample and closure]('+link+').\n\n'+s)
f=R/'README.md';s=f.read_text();marker='# Synapse LIE\n\n';assert marker in s
s=s.replace(marker,marker+'[R680 actual packed-HC GPU result](docs/'+link+')\n'+brief+'\n',1);f.write_text(s)
f=R/'docs/reference/ABI.md';s=f.read_text();f.write_text('## 2026-10-31 — private HC packed-layout GPU qualification\n\nThe new qualifier reuses the C17 fixed-surface span/shape owner. Three\nprivate four-pointer entries retain borrowed buffers/stream and32-byte ABI,\noriginal F16 operands,ordered K16/F32 chains,SiLU and F32/RN-half outputs.\nActual graph checks observe each distinct grid and symbol before argument\ndecoding. All normal bench/server dispatch and public session/model contracts\nremain unchanged;R680 numerical pass and performance regression do not admit\na production path. No new precision conversion or model packing.\n\n'+s)
f=D/'LATEST-EXPERIMENT-TESTS.md';s=f.read_text().replace('[latest GPU operator timings](IQ2-HEADER-REUSE-COMPONENT-R673.md)','[latest GPU operator timings](HC-DOWN-PACKED-R680.md)')
marker='|---|---|---|---|\n';assert marker in s
rows='''| R680 packed HC complete operator |4qualifier CTests/sanitizers,49method/stage/failure controls,exact saved fullCPUreplay|Two actual GPU comparisons/review/driver0;240pairs/432FP64/336timed arrays/graphs/images/53hashes/two scans|Operator0.731318→0.775851ms(+6.089417%);matched+5.137672%,0/24faster,both orders slower;privateOFF;[every sample](HC-DOWN-PACKED-R680.md). No model retry because complete operator regresses.|
| R679 packed HC implementation |8CPU/sanitizer/entry/layout tests,65536original half patterns,canonical arithmetic composition,exact native ISA/metadata and zero spills|Completed by R680;R679 itself CPU/static only|No model PP/TG or default change|
| R678 current phase/HC byte intake |194kernel/58family rows,time sums/raw hashes/one-step divisor/source bytes independently verified|Reuses closed R677 traces,no new GPU request|HC302.357ms/chunk,HCdown87.672ms;logical requests are not physical DRAM;[full table](CURRENT-PHASE-COSTS-R678.md)|
'''
s=s.replace(marker,marker+rows,1).replace('Fresh model retry pending;[fix]','Actual model verification completed by R677;[fix]').replace('PP2048/TG128 model screen remains open;[actual integration tests]','PP2048/TG128 model screen completed by R677;[actual integration tests]').replace('both orders favorable;model gate open;[all results]','both orders favorable;R677 model follow-up complete/privateOFF;[all results]')
f.write_text(s)
f=R/'docs/COORDINATION.md';s=f.read_text();f.write_text('## 2026-10-31 — R680 actual packed HC FINE\n\nRun`'+p['label']+'`,plan`'+r['plan_sha256']+'`.\nTwo fixtures,masked preflights,frozen reviewer and driver0;53hashes,exact\nfull saved CPU replay and two independent external scans pass. Strong`'+r['strong_sha256']+'`;\nrelease`'+r['release_sha256']+'` at`'+r['released_at']+'`.\nOwnedPID/start/groups absent,KFDempty,boot/modelstat/registry links exact.\nScans precede CPUreplay;no later scan or waived-lock/port action claimed.\nOwner-waived leases=[]/ports=[];no owned job,lease,waiter,reservation or future\ngrant remains. Operator regresses/privateOFF;normalR654selected,MTPpaused.\nNew GPU scope needs a fresh frozen plan/live admission;no remote cleanup.\n\n'+s)
# All current aliases agree with the latest actual closed window.
f=E/'CURRENT.json';j=read(f);j['previous_latest_release_before_R680']=j['latest_release']
receipt=dict(label=p['label'],plan_sha256=r['plan_sha256'],strong_sha256=r['strong_sha256'],release_sha256=r['release_sha256'],released_at=r['released_at'],passed=True,
 actual_exit_code=0,artifact_hashes_verified=53,external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False,status='OPERATOR_NUMERICAL_PASS_LATENCY_REGRESSION_PRIVATE_OFF')
for k in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):j[k]=dict(receipt)
for k in ('runtime','active_runtime','active_gpu_window','pending_frozen_scope'):j[k]=None
j.update(owned_GPU_work_remaining=False,goal_complete=False,goal_achieved=False,
 previous_goal_turn_classification='no_progress:previous turn verified/reported already completed R677;this turn implements distinct R679 and completes actual R680 GPU gate',
 last_goal_turn=dict(classification='progress',closed='R678current phase/sourceprice,R679distinct HCpacked source/build/8tests/ISA,R680actual240GPUarraypairs/432FP64/timings/53hashes/CPUreplay/closure',goal_complete=False),
 r678_current_phase_intake=dict(record='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PHASE-COSTS-R678.md',GPU_used=False,new_model_requests=0,kernel_rows=194,family_rows=58,HC_source_price_complete=True,all_family_byte_prices_complete=False),
 r679_hc_packed_preparation=dict(CPU_CTests=8,native_control_exact=True,actual_GPU_followup='R680'),
 r680_hc_packed_GPU_test=r)
j['next']=j['next_action']=r['next'];j['selected']='R654automatic normal retained;R680privatepackedHC OFF after both actual complete-operator comparisons regress. Preserve R673componentpositive/R677modelcounterevidence. MTP optimization paused.'
f.write_text(json.dumps(j,indent=2)+'\n')
print(json.dumps(dict(passed=True,normal_R654_unchanged=True,latest_release=r['release_sha256'],roadmap_updated=True,test_index_updated=True)))
