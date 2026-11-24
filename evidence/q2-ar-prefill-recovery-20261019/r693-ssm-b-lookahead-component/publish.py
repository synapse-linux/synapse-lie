# SPDX-License-Identifier: MIT
"""Publish actual complete-operator results, full coverage and preparation provenance."""
import ast,csv,hashlib,json,subprocess
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;A=E/'r692-ssm-b-lookahead-preparation';I=E/'r691-current-ssm-readiness-intake'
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
(D/'SSM-B-LOOKAHEAD-COMPONENT-R693-SAMPLES.csv').write_bytes((H/'samples.csv').read_bytes())
peak={}
for file in root.glob('*.observations.json'):
    for sample in read(file):
        for key,value in sample['sensors'].items():
            if key.startswith(('k10temp/temp','amdgpu/temp'))and key.endswith('_input'):
                name=key.split('/')[0];peak[name]=max(peak.get(name,-999999),value)
assert peak['k10temp']<=100000
a=read(A/'static-audit.json');intake=read(I/'intake.json');assert a['passed']and intake['passed']
assert a['unchanged_native_function_count']==28 and a['static_64_WMMA_preserved']and a['no_private_scratch_or_spills']
for key,digest in p['source_sha256'].items():assert sha(R/key)==digest,key
normal=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in normal['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
pipeline=read(A/'pipeline-audit.json');assert pipeline['passed']and pipeline['static_pipeline_mechanism_changed']
assert pipeline['roles']['parent']['fragments_with_matrix_work_after_issue_before_use']==0
assert pipeline['roles']['candidate']['fragments_with_matrix_work_after_issue_before_use']==30
bindings=[json.loads(line)for line in(root/'numerical/fixture.jsonl').read_text().splitlines()if 'ssm_compact_timing_binding'in line]
assert len(bindings)==2
origins=[dict(arm=x['ssm_compact_timing_binding'],banks_mod256=[[v%256 for v in bank]for bank in x['banks']])for x in bindings]
assert all(bank==[0,32,64,64,64,64]for arm in origins for bank in arm['banks_mod256'])
summary=dict(passed=True,previous_goal_turn='progress',decision='NEGATIVE_COMPLETE_OPERATOR_RETAIN_OFF',
 native_ms_per_call=float(native),candidate_ms_per_call=float(candidate),latency_delta_percent=float(delta),
 order_latency_change_percent=orders,faster_measured_pairs=0,measured_pairs=6,warmup_pairs=2,all_samples_preserved=True,
 full_array_pairs=q['full_array_pairs'],FP64_witness_pairs=q['fp64_witness_pairs'],changed_input_graph_replays=q['graph_replays'],
 timed_complete_array_comparisons=q['timed_complete_array_comparisons'],private_full_array_pairs=q['private_full_array_pairs'],native_only_tail_cases=q['native_tail_control_cases'],
 model_inference=False,model_performance_assessed=False,quality_assessed=False,normal_default_changed=False,MTP_paused=True,
 artifact_hashes_verified=32,local_artifacts=31,full_raw_arrays_retained_and_replayed_remote=True,
 plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
 external_retirement_passed=True,CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,
 actual_fixture_timing_pointer_origins=origins,actual_SSM_model_pointer_origins_observed=False,
 hardware_stall_or_occupancy_cause_proven=False,all28_native_functions_exact=True,
 actual_static_pipeline_realized=True,used_VGPR=[211,251],static_LDS_bytes=[49152,49152],scratch_bytes=[0,0],
 CPU_preparation_CTests=3,CPU_qualifier_CTests=17,source_composition_tests=5,method_refusals=60,fresh_state_refusals=20,
 owned_GPU_work_remaining=False,future_grant=False,postprocessing_added_after_freeze=True,goal_complete=False,
 next='Keep this concrete LDS-lookahead candidate OFF. Audit the retained current SSM projection versus fused-convolution stage cost and operand reuse before another distinct SSM candidate; do not infer a hardware ceiling, retry unchanged, or alter AR/MTP.')
(H/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
(R/'docs/development/validation/qwen-ssm-b-lookahead-component-r693-2026-10-31.json').write_bytes((H/'result.json').read_bytes())
prov=dict(license='MIT',upstream_commit='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
 canonical_numerical_source='kernels/hip/qwen_flash/f16_projection_body.inc',canonical_source_sha256=sha(R/'kernels/hip/qwen_flash/f16_projection_body.inc'),
 current_parent='R654 originalQ8 buffer/LDS-colour/fixed-grid',axis='One-token-tile LDS B-fragment lookahead',
 adaptation='Reversible replacement of the B-fragment consumer only;unchanged cooperative global stage,K16/F32 arithmetic,CTA barriers,conv/history/tail. Same shared C17 owner and160-byte ABI.',
 source_sha256=a['source_sha256'],GPU_qualification='R693 complete synthetic operator;not original-model inference',normal_default=False)
(R/'third_party/gufo/qwen-ssm-b-lookahead.json').write_text(json.dumps(prov,indent=2)+'\n')
table='\n'.join(f"| {x['timing_round']} | {'warmup'if x['warmup']else'measured'} | {'parent'if x['first']==0 else'candidate'} | {x['native_ms_per_call']:.9f} | {x['candidate_ms_per_call']:.9f} | {x['latency_change_percent']:+.6f}% |"for x in rows)
report='SSM-B-LOOKAHEAD-COMPONENT-R693.md'
(D/report).write_text(f'''<!-- SPDX-License-Identifier: MIT -->
# R691–R693: current SSM readiness and actual LDS-lookahead test

The distinct LDS-fragment lookahead is numerically correct but slower in all
six measured pairs and both orders. It remains private and OFF; normal R654
and all canonical model rates are unchanged. No model PP/TG follows from this
synthetic operator result.

| Complete original-Q8 projection plus convolution boundary | Parent | Lookahead |
|---|---:|---:|
| Mean GPU ms/call | {float(native):.9f} | {float(candidate):.9f} |
| Latency change | reference | {float(delta):+.6f}% |

AB/BA changes: {orders['0']:+.6f}% / {orders['1']:+.6f}%;0/6 faster pairs.
Three distinct weight banks,24 equal conditioning calls per arm,three complete
operators per event,two warmup pairs;all8 pairs and slow samples retained.

| Round | Status | First | Parent ms/call | Lookahead ms/call | Change |
|---:|---|---|---:|---:|---:|
{table}

## Selected path and implemented mechanism

R691 preprocesses the exact normal R654 compile recipe and binds its complete
selected SSM ELF function to the retained original-model trace:36 calls and
145.7562255ms per2048-token chunk. Full-token mode is false in this selected
kernel;the lexical full_b0..3 value-consuming assembly is inactive. Removing
that block would not optimize the selected SSM body. The first source-audit
anchor incorrectly expected __global__ after macro preprocessing and failed;
the corrected actual function declaration and its unchanged ISA pass. Both
versions and actual exits are preserved.

R692 composes one private B-fragment consumer from the canonical MIT numerical
port. Each independent token-tile accumulator preloads the next LDS fragment,
then performs the same low/high K16 WMMA sequence. Global Q8 decoding and input
lookahead,grid4,LDS colouring,both cross-wave barriers,convolution/history and
tail publication remain. Shared C17 validation and the original160-byte ABI
are reused;all28 native functions and complete metadata remain exact.

Byte-checked static issue/use analysis finds other WMMA work between LDS issue
and first use for30/32 candidate B fragments,versus0/32 parent fragments.
The intended scheduling change is realized,unlike the old R574 fence ablation.
It costs211→251 usedVGPR;LDS remains49152bytes,64 staticWMMA andzero spills.
These resource counts and the measured loss do not establish an occupancy or
stall-cycle cause. No F32 narrowing,requantization,weight repack or algorithmic
arithmetic change occurs.

## Actual GPU scope and verification

Frozen fixture,independent review and original driver exit0. All22 full array
pairs,44 independentFP64 witness pairs,three changed-input graphs,48 timed
complete-array checks,guards/required stores and25 invalid bindings pass.
Ten array pairs qualify the private2048-row path;six other row-count cases
are native tail controls. Actual graph functions,152 arguments,edges and the
complete29-function loaded module pass. All32 artifact hashes and the exact
saved full-array CPU replay pass;31 metadata artifacts are local and the raw
array archive remains remote. Source/readers are pinned by the frozen plan.

Actual timing-bank pointer residues modulo256 are W/X/conv/history/QKV/out
=[0,32,64,64,64,64] in both arms. This retains the prior SSM fixture envelope;
it is not a measurement of actual SSM model origins and is not the R690 plain
output family. No broader allocation-invariant claim or unchanged model retry.
All source/entry/sanitizer3CTests,17qualifierCTests,five composition checks,
60method and20fresh-state controls pass. An initial CPU-only logical-event
count expected46080 instead of39936;the calculation was corrected without
changing events/assertions and its original source/exit remain. No GPU retry.

Two external scans find owned PID/start/groups absent,KFDempty,unchanged boot/
modelstat and exact registry/strong/release links. They precede CPU replay;
no later scan or waived-lock/port action is claimed. CPU/GPU sampled peaks
{peak['k10temp']/1000:.3f}/{peak['amdgpu']/1000:.3f}C;CPU bound100C. Owner-waived
leases=[]/ports=[];no owned job,lease,waiter,reservation or future grant remains.
No remote build/install/tuning/model hash/conversion/cleanup or task-quality
claim. MTP optimization remains paused.

{summary['next']}

Plan `{summary['plan_sha256']}`.
Strong `{summary['strong_sha256']}`.
Release `{summary['release_sha256']}` at `{summary['released_at']}`.

[Every warmup/measured pair](SSM-B-LOOKAHEAD-COMPONENT-R693-SAMPLES.csv).
[Prior current-family attribution](CURRENT-PHASE-COSTS-R678.md).
''')
state=read(E/'CURRENT.json')
receipt=dict(label=p['label'],plan_sha256=summary['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,future_grant=False)
for key in ['latest_release','latest_actual_release','latest_remote_window','latest_window']:state[key]=dict(receipt)
state['latest_completed_block']='R691/R692/R693 selected-SSM source/ISA intake and numerically complete negative LDS-lookahead GPU test'
state['latest_local_preparation']=dict(label='R692',passed=True,GPU_used=False,source_CTests=3,qualifier_CTests=17,static_pipeline_realized=True)
state['latest_operator_qualification']=dict(label='R693',report=str((D/report).relative_to(R)),passed=True,latency_delta_percent=float(delta),model_PP_TG_measured=False)
state['latest_result_commit_reference']='Git history: R691/R692/R693 SSM LDS-lookahead qualification'
for key in ['runtime','active_gpu_window','active_runtime']:state[key]=None
state['owned_gpu_work_remaining']=False;state['next']=state['next_action']=summary['next']
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(summary))
