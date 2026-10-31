# SPDX-License-Identifier: MIT
"""Publish actual complete-operator results, full coverage and preparation provenance."""
import ast,csv,hashlib,json,subprocess
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;A=E/'r664-ssm-k32-loop-preparation';I=E/'r663-current-phase-intake'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');s=read(root/'strong-closure.json');release=read(root/'release.json')
review=read(root/'independent-review.json');q=review['case_results']['numerical'];timing=q['timing'];driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and v['full_array_CPU_replay']and review['passed']
assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert sha(root/'plan.json')==sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
assert sha(root/'strong-closure.json')==release['strong_closure_sha256']==v['strong_sha256']
assert sha(root/'release.json')==v['release_sha256']
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
replay=read(H/'remote-full-array-replay.json')
assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']and len(s['artifact_hashes'])==32
for name,digest in s['artifact_hashes'].items():
    if Path(name).name!='arrays.bin.gz':assert sha(root/name)==digest,name
pairs=timing['pairs'];measured=[x for x in pairs if not x['warmup']]
assert len(pairs)==8 and len(measured)==6 and all(x['calls']==3 for x in pairs)
def average(rows,key):return sum(Fraction(str(x[key]))for x in rows)/sum(x['calls']for x in rows)
native=average(measured,'native_ms');candidate=average(measured,'candidate_ms');delta=100*(candidate/native-1)
assert abs(float(native)-timing['native_ms_per_call'])<1e-12
assert abs(float(candidate)-timing['candidate_ms_per_call'])<1e-12
orders={str(first):float(100*(average([x for x in measured if x['first']==first],'candidate_ms')/average([x for x in measured if x['first']==first],'native_ms')-1))for first in [0,1]}
assert all(x['candidate_ms']>x['native_ms']for x in measured)and all(x>0 for x in orders.values())
fields=['timing_round','warmup','first','calls','native_ms','candidate_ms','native_ms_per_call','candidate_ms_per_call','latency_change_percent']
rows=[]
for x in pairs:rows.append(dict(x,native_ms_per_call=x['native_ms']/3,candidate_ms_per_call=x['candidate_ms']/3,latency_change_percent=100*(x['candidate_ms']/x['native_ms']-1)))
with(H/'samples.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
(D/'SSM-K32-LOOP-COMPONENT-R665-SAMPLES.csv').write_bytes((H/'samples.csv').read_bytes())
peak={}
for file in root.glob('*.observations.json'):
    for sample in read(file):
        for key,value in sample['sensors'].items():
            if key.startswith(('k10temp/temp','amdgpu/temp'))and key.endswith('_input'):
                name=key.split('/')[0];peak[name]=max(peak.get(name,-999999),value)
assert peak['k10temp']<=100000
a=read(A/'static-audit.json');intake=read(I/'intake.json');assert a['passed']and intake['passed']
assert a['unchanged_native_function_count']==28 and a['intended_K32_loop_realized']and a['no_private_scratch_or_spills']
for key,digest in p['source_sha256'].items():assert sha(R/key)==digest,key
normal=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in normal['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
old=read(A/'before-host-isolation/static-audit.json')
from sys import path as search_path
search_path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import function_extent
old_image=A/'before-host-isolation/images/co00.hsaco';new_image=R/a['image']['path']
for symbol in [x['symbol']for x in a['unchanged_native_functions']]+[a['symbols']['candidate']]:
    assert function_extent(old_image,symbol)[1:]==function_extent(new_image,symbol)[1:],symbol
binding=dict(passed=True,all29_initial_and_final_device_bodies_exact=True,
    corrected_boundary='Retain exact native HC device declaration and real function pointer;omit unrelated HC qualification host calls;reuse original fixed-grid parent enqueue.',
    failed_link_and_missing_helper_and_native_inventory_refusals_retained=True,
    final_object=a['object'],final_image=a['image'],numerical_recompilation_claim='R664 host-boundary correction rebuilt locally before GPU freeze;R665 links final exact object without recompilation',
    no_GPU_during_preparation=True,normal_binaries_unchanged=True)
(A/'final-binding-proof.json').write_text(json.dumps(binding,indent=2)+'\n')
source=R/'third_party/gufo/qwen-ssm-k32-loop.json'
source.write_text(json.dumps(dict(license='MIT',upstream_commit='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    canonical_numerical_source='kernels/hip/qwen_flash/f16_projection_body.inc',canonical_source_sha256=sha(R/'kernels/hip/qwen_flash/f16_projection_body.inc'),
    current_parent='R654 originalQ8 buffer/LDS-colour/fixed-grid',axis='K32 compiler-unroll policy only',
    adaptation='One reversible unroll pragma over generated current-parent body;no persistent numerical copy. Shared C17 span/shape owner and original 160-byte ABI.',
    source_sha256=a['source_sha256'],GPU_qualification='R665 complete synthetic operator,not original-model inference',normal_default=False),indent=2)+'\n')
summary=dict(passed=True,decision='NEGATIVE_COMPLETE_OPERATOR_RETAIN_OFF',native_ms_per_call=float(native),candidate_ms_per_call=float(candidate),latency_delta_percent=float(delta),
    order_latency_change_percent=orders,faster_measured_pairs=0,measured_pairs=6,warmup_pairs=2,all_samples_preserved=True,
    full_array_pairs=q['full_array_pairs'],FP64_witness_pairs=q['fp64_witness_pairs'],changed_input_graph_replays=q['graph_replays'],
    timed_complete_array_comparisons=q['timed_complete_array_comparisons'],private_full_array_pairs=q['private_full_array_pairs'],native_only_tail_cases=q['native_tail_control_cases'],
    model_inference=False,model_performance_assessed=False,quality_assessed=False,normal_default_changed=False,MTP_paused=True,
    artifact_hashes_verified=32,local_artifacts=31,full_raw_arrays_retained_and_replayed_remote=True,
    plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    external_retirement_passed=True,CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,
    owned_GPU_work_remaining=False,future_grant=False,postprocessing_added_after_freeze=True)
(H/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
(R/'docs/development/validation/qwen-ssm-k32-loop-component-r665-2026-10-31.json').write_bytes((H/'result.json').read_bytes())
table='\n'.join(f"| {x['timing_round']} | {'warmup'if x['warmup']else'measured'} | {'parent'if x['first']==0 else'candidate'} | {x['native_ms_per_call']:.9f} | {x['candidate_ms_per_call']:.9f} | {x['latency_change_percent']:+.6f}% |"for x in rows)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R665: complete current-parent SSM K32-loop GPU result

Correctness passes;latency regresses in all six measured pairs and both orders.
The private option remains OFF. No model retry or normal selection follows.

| Complete projection plus convolution boundary | Parent | K32 loop |
|---|---:|---:|
| Mean ms/call | {float(native):.9f} | {float(candidate):.9f} |
| Latency change | reference | {float(delta):+.6f}% |

AB/BA latency changes:{orders['0']:+.6f}%/{orders['1']:+.6f}%.
Three distinct original-Q8 weight banks,24 equal conditioning calls before
each arm,three full operators per timed arm. Two warmup pairs and every
slower sample remain. Copies/oracles/archiving stay outside GPU events.
These are operator milliseconds,not model PP/TG or task quality.

| Round | Status | First | Parent ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
{table}

The current normal fixed2048 grid is the measured parent. Non2048 controls
use the original dynamic-row path separately;neither fixed2048 kernel is
used to qualify tails. Both arms preserve Q8_0 bytes,F16 reconstruction,
ordered K16/F32 arithmetic,256x128/BK2/8-wave ownership,buffer addressing,
LDS colouring,grid4,convolution/history and the160-byte/12-argument ABI.
Only K32 compiler unrolling differs. This adds no quantization or precision
narrowing. R664's smaller static code and211->210 usedVGPR do not establish
fewer dynamic operations,higher occupancy or speed;the full GPU test rejects
this concrete tradeoff without vetoing the entire SSM family.

All22 full array pairs,44 independent FP64 witness pairs,three changed-input
graphs,48 timed full-output comparisons,guards/stores and25 invalid bindings
pass. Ten private array pairs cover2048 rows;the six other row-count cases
are native controls. Exact graph functions/arguments/edges and the complete
actually loaded29-function module match. Frozen fixture/review/driver0.
All32 artifacts are hash-verified;31 small artifacts are local,the full array
archive remains remote. A GPU-masked CPU replay checks all saved arrays again,
exactly reproduces the frozen result and rehashes all32 artifacts.

Two external scans find ownedPID/start/groups absent,KFDempty,unchanged boot/
model stat and exact registry/strong/release links. They precedeCPUreplay;
no extra later scan or waived-lock/port action is claimed. CPU/GPU peaks
{peak['k10temp']/1000:.3f}/{peak['amdgpu']/1000:.3f}C;CPUbound100C. Owner-waived
leases=[]/ports=[];no owned job,lease,waiter,reservation or future grant remains.

Local preparation failures remain:a link to an unrelated HC qualification
host lookup,then a missing native layout include,and the native-inventory
gate detecting an uninstantiated template. The corrected boundary retains
all29 device bodies exactly and uses real native enqueue code,without stubs
or extra numerical dependencies. A stale predecessor constant was refused
by the CPU freeze check and corrected before GPU admission. All final3
source/entry/sanitizer CTests,17 qualifier CTests,60 method controls and20
fresh-state/binding controls pass. No remote build,model inference,install,
tuning,conversion,cleanup or normal-default change occurs.

Plan `{sha(H/'window-plan.json')}`.
Strong `{v['strong_sha256']}`.
Release `{v['release_sha256']}` at `{release['released_at']}`.

[Every timing sample](SSM-K32-LOOP-COMPONENT-R665-SAMPLES.csv).
[Current phase attribution](CURRENT-PHASE-COSTS-R663.md).
[Source/build/ISA evidence](SSM-K32-LOOP-PREPARATION-R664.md).
'''
(D/'SSM-K32-LOOP-COMPONENT-R665.md').write_text(text)
print(json.dumps(summary))
