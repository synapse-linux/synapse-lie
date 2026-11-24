# SPDX-License-Identifier: MIT
"""Publish the complete comparison without a gain floor or default claim."""
import csv,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
j=read(H/'result.json');p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json')
assert j['passed'] and read(H/'analysis-thermal/result.json')['exit_code']==read(H/'replay-thermal/result.json')['exit_code']==0
peaks={}
for f in r.glob('*.observations.json'):
 for row in read(f):
  for key,val in row.get('sensors',{}).items():
   if key.endswith('_input')and '/temp' in key and type(val)is int:peaks[key]=max(peaks.get(key,val),val)
assert peaks and peaks['k10temp/temp1_input']<100000
j.update(observed_peaks_mC=peaks,CPU_limit_C=100)
j['decision']=dict(retain_small_positive_for_full_context_qualification=True,aggregate_PP_positive_in_both_orders=all(x['PP_delta_percent']>0 for x in j['pairs']),per_context_mixed_results_retained=True,default_promoted=False,full256K_qualification_pending=True,normal_shared_product_delivery_pending=True,no_minimum_gain_floor=True,no_fitted_context_cutoff=True,AR_causal_gain_claimed=False,buffer128_private_OFF=True)
assert j['decision']['aggregate_PP_positive_in_both_orders']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report=D/'Q2-CODE-GLOBAL32-MODEL8K-R635.md';csvfile=D/'Q2-CODE-GLOBAL32-MODEL8K-R635-SAMPLES.csv'
shutil.copyfile(H/'samples.csv',csvfile)
rows='\n'.join(f"| {x['context']} | {x['control']['PP']:.6f} | {x['candidate']['PP']:.6f} | {x['PP_delta_percent']:+.6f}% | {x['control']['AR']:.6f} | {x['candidate']['AR']:.6f} |"for x in j['points'])
orders='\n'.join(f"| {x['order']} | {x['PP_delta_percent']:+.6f}% | {x['AR_delta_percent']:+.6f}% |"for x in j['pairs'])
walks='\n'.join(f"| {name} | {rates['PP']:.6f} | {rates['AR']:.6f} |"for name,rates in j['walk_aggregates'].items())
a=j['aggregate'];ledger=j['diagnostic_profile_ledgers'][0]
report.write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R635: original-Q2 global32 shared-core model comparison

All eight commands, two masked preflights, frozen independent review, 147
artifact hashes, exact post-release CPU replay and two external scans pass.
Retain the small positive aggregate PP in both orders for full-context
qualification; the normal R627 product remains selected and MTP remains paused.
There is no minimum gain floor. The 6K/8K losses and warmup samples remain.

One binary and executable path, original read-only Qwen Q2 weights, shared
C17/core/executor corpus walk, C1 AR/noMTP, PP2048/chunk2048/TG128,2/4/6/8K.
Context capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto with the existing
temporary-prefix snapshots. No model repacking, new mirror, precision narrowing
or quantization. Only the private prefill global32 option differs; normal SSM
R627 is active in both arms. All decoder dispatch/other prefill geometry match.
Two separate8K/TG1profiles and two full process warmups precede four unprofiled
control/candidate/candidate/control walks. Profiles are not throughput evidence.

## Complete measured rates

| Context | Native PP t/s | Global32 PP t/s | PP change | Native AR t/s | Global32 AR t/s |
|---:|---:|---:|---:|---:|---:|
{rows}

Equal-token aggregate PP **{a['control']['PP']:.6f} to {a['candidate']['PP']:.6f}
tok/s ({a['PP_delta_percent']:+.6f}%)**. Aggregate AR {a['control']['AR']:.6f}
to {a['candidate']['AR']:.6f} ({a['AR_delta_percent']:+.6f}%); dispatch is unchanged,
so this is a guard and no causal decode acceleration is claimed.

| Order | PP change | AR guard change |
|---|---:|---:|
{orders}

| Complete walk | PP t/s | AR t/s |
|---|---:|---:|
{walks}

[All24warmup/measured context samples](Q2-CODE-GLOBAL32-MODEL8K-R635-SAMPLES.csv)
are retained. Each context has only two measured observations per arm. The
aggregate is positive in both orders, but only5/8context/order pairs improve;
2K is positive in both, while 4K/6K/8K each have opposing pair signs. No stable
all-context speedup or noninferiority is established. Keep the small positive
for a matched full256K qualification; do not derive a context cutoff from four
means or discard it solely for being small. Neither the full curve nor normal
product delivery is closed by this private8Kcomparison.

## Actual selection, numerical and residency checks

All26physical input frontiers and all24full128-IDwalk outputs plus twoTG1
outputs match. Each profile has192native/global32Q2down launches,48per2048chunk;
only that exact kernel name is normalized. Every other prefill geometry and the
ordinary AR counts match. Complete native and candidate loaded image bytes are
checked in BOTH arms, including OFF. This proves those required modules are
resident; no complete inventory of every runtime module is claimed.

Bench/server/captured clients share the same C17 phase owner and fatbin.
All36selected GPU images remain exact. The private candidate has exactly the
R631complete function/data/metadata; adding the host residency query changes
only CUID/hash/debug image sections. That full-image difference is explicit,
and each newly loaded image is checked against its actual build. The entry
borrows the original buffers/stream and propagates load/enqueue errors without
native retry. No task-quality or HTTP-serving run is claimed.

The diagnostic Q2 target sum changes
{ledger['kernel_delta_ns']['Q2 complete scaled-half down']/1e6:+.6f}ms across four
chunks; every signed family delta is retained in the receipt. Whole diagnostic
kernel/span/gap/overlap accounting closes with zero residual. This single traced
pair does not establish the cause of the separate throughput delta.

## Preserved failures and closure

R632 CPU compilation/qualification passes three focused CTests, including
ASan/UBSan. The initial full-image equality assertion correctly rejects changed
CUID/debug sections; the subsequent audit proves exact numerical sections,
function and metadata. A build reader also initially requires an inlined helper
symbol, then a resume reader assumes an old command count; actual exit1logs and
source bytes remain. Corrected readers verify actual C ABI relocations and
complete shared archives. No failing exit is rewritten as success.

R633 fails its streaming inventory before admission: zero GPU/model requests,
zero owned jobs, no registry event; exact strong receipt remains. R634 completes
both profiles and control warmup with model exit0, then its case reviewer exits1
because method preparation confuses bench event counts with Q2 dispatch counts.
It stops before ABBA and strongly closes/releases. Its66hashes, two clean external
scans and independent CPU diagnosis remain. The failing frozen result stays
failed; the corrected event contract is tested on those saved outputs before
R635. Current method checks include44scope refusals,six actual streaming-tar
refusals and19fresh-state refusals; these CPU controls are not GPU runs.

R635 driver {j['driver_elapsed_s']:.3f}s,exit0. Sampled CPU/GPU peaks
{peaks['k10temp/temp1_input']/1000:.3f}/{peaks.get('amdgpu/temp1_input',0)/1000:.3f}C,
CPUlimit100C. Strong SHA256 `{j['strong_sha256']}`; release SHA256
`{j['release_sha256']}` at `{j['released_at']}`. Two external scans find owned
PID/start/groups absent,KFDempty,unchanged boot/modelstat,exact registry/receipt
links. Scans precede CPUreplay; no later scan is claimed. Leases=[]/ports=[]are
owner-waived; no waived operation, peer notice or future grant is claimed.
No own GPUjob/waiter/reservation remains.

[Result receipt](../../../../../development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json).
[R631complete numerical comparison](Q2-CODE-ADDRESS-COMPONENT-R631.md).
''')
j['performance_files_sha256']={str(f.relative_to(R)):sha(f)for f in [report,csvfile]};j['verification_sha256']=sha(H/'verification.json');j['CPU_replay_sha256']=sha(H/'independent-exact-CPU-replay.json')
(H/'result.json').write_text(json.dumps(j,indent=2)+'\n')
receipt=R/'docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json';receipt.write_text(json.dumps(j,indent=2)+'\n')
CURRENT=E/'CURRENT.json';c=read(CURRENT);c['previous_goal_turn_classification']='no_progress';c['current_goal_turn_classification']='progress';c['last_completed_block']='R635 original-Q2 global32 model8K comparison released and exactly CPU replayed';c['latest_test_visibility']='R635 actual original-model ABBA/147hashes/CPUreplay; R633 pre-admission stage failure and R634 model0/case-review1 preserved';c['previous_latest_release_before_R635']=c['latest_release'];c['latest_release']=dict(label=p['label'],plan_sha256=j['plan_sha256'],strong_sha256=j['strong_sha256'],release_sha256=j['release_sha256'],workload_passed=True,actual_launch_exit=0,independent_retirement_verified=True,external_passed=True,released_at=j['released_at'],status='GPU_MODEL_QUALIFIED')
c['r635']=dict(status='MODEL8K_PASSED_SMALL_PP_POSITIVE_FULL_CONTEXT_PENDING',GPU_used=True,receipt=str(receipt.relative_to(R)),receipt_sha256=sha(receipt),normal_default_changed=False,aggregate=j['aggregate'],pairs=j['pairs']);c['r632']['actual_GPU_followup']='R635';c['r632']['model8K_qualified_by']='R635';c['active_runtime']=None;c['active_gpu_window']=None;c['owned_gpu_work_remaining']=False;c['next_CPU_action']='Prepare matched same-binary original-model C1 PP2048/chunk2048/TG128 global32 full256K qualification. Retain +0.044945%aggregate/both positive orders,all6K/8Klosses/warmup data; no fitted cutoff or minimum gain floor. R627 remains selected;buffer128OFF;MTPpaused.'
c['goal_achieved']=False;c['goal_complete']=False;CURRENT.write_text(json.dumps(c,indent=2)+'\n')
new=f'''## 2026-10-30 — R635 original-Q2 global32 model test complete

Eight actual model commands/two masked preflights/review/driver0;147hashes,
exact saved CPUreplay and two external retirement scans pass. Same binary/path,
shared-core PP2048/chunk2048/TG128,C1AR/noMTP,2K–8K ABBA. PP aggregate
1610.139406to1610.863090tok/s(+0.044945%);orders+0.074204/+0.015721%.
2K1703.151813to1707.395290(+0.249154%);6K/8Kmeans-0.062244/-0.014350%remain.
AR unchanged dispatch guard+0.118491%is not a causal gain. All outputs/prefixes,
192Q2calls per profile,other geometry and both loaded-image roles in BOTH arms
pass. R632shared source/build/threeCPU-Ctests complete;R633pre-admission stage
failure andR634model0/case-review1event-contract failure remain preserved.

Retain the small positive for full256Kqualification without a gain floor or
fitted context cutoff. Normal R627 remains selected,MTPpaused;normal delivery
and full curve are open. Scope strongly closed/released;no own GPUwork remains.
[Full table,samples,failures and receipts](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-GLOBAL32-MODEL8K-R635.md).

'''
progress=R/'docs/PROGRESS.md';progress.write_text(new.replace('(docs/benchmarks/','(benchmarks/')+progress.read_text())
readme=R/'README.md';s=readme.read_text();pos=s.index('\n\n')+2;readme.write_text(s[:pos]+new+s[pos:])
index=D/'LATEST-EXPERIMENT-TESTS.md';s=index.read_text();pos=s.index('\n\n')+2;index.write_text(s[:pos]+'''The latest completed GPU/model test is [R635](Q2-CODE-GLOBAL32-MODEL8K-R635.md):
eight commands/review0,147hashes,exact CPUreplay,two clean external scans.
Global32 PP+0.044945%aggregate,both orders positive;2K+0.249154%,6K/8Kmeans
-0.062244/-0.014350%retained. All outputs and required loaded images in BOTH arms
match. Small positive retained for full256Kqualification;normal R627/MTPpause
unchanged. R633 failed before admission;R634model commands0/case-review1failed
the event contract and stopped before ABBA. These failures are not hidden.

The previous component result remains below; its model follow-up is now R635.

'''+s[pos:].replace('The latest actual GPU experiment is [R631','The earlier actual GPU component is [R631',1))
coord=R/'docs/COORDINATION.md';coord.write_text(f'''## 2026-10-30 — R635 original-model global32 FINE

Run`{p['label']}`,planSHA256`{j['plan_sha256']}`.
Eight commands/two masked preflights/review/driver0;147hashes/exact CPUreplay.
StrongSHA256`{j['strong_sha256']}`;releaseSHA256`{j['release_sha256']}`
at`{j['released_at']}`. Two external scans verify owned PID/start/groups absent,
KFDempty,unchanged boot/modelstat,exact registrylinks. Scans precede CPUreplay;
no later scan claimed. Owner-waivedleases=[]/ports=[];no waived operation or
peer notice claimed. R633pre-admission failure andR634review failure remain.
No own GPUjob/FD/lease/waiter/reservation/futuregrant remains. Normal R627
selected,MTPpaused. A later scope needs its own frozen plan and live gates.
No model payload hash,remote build/install/tuning or foreign cleanup.
[Actual result](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-GLOBAL32-MODEL8K-R635.md).

'''+coord.read_text())
prov=R/'third_party/gufo/qwen-q2-code-address-model.json';x=read(prov);x.update(GPU_model_qualified=True,qualification='docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json',default_enabled=False,full256K_qualification_pending=True,normal_product_delivery_pending=True);prov.write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(dict(published=True,PP_delta_percent=a['PP_delta_percent'],normal_default_changed=False,next='matched full256K qualification')))
