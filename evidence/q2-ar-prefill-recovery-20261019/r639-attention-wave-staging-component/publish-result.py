# SPDX-License-Identifier: MIT
"""Publish actual bit-exact GPU results and every signed operator timing cell."""
import base64
import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
plan=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip()
assert sha(H/'window-plan.json')==want
run=H/plan['label'];v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
summary=read(H/'timing-summary.json');external=read(H/'external-check.json')
strong=read(run/'strong-closure.json');release=read(run/'release.json');review=read(run/'independent-review.json')
driver=read(H/'actual-window-driver-result.json')
assert all(x['passed']for x in(v,replay,summary,external,strong,release,review))
assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert v['artifact_hashes_verified']==replay['artifact_hashes_verified']==len(strong['artifact_hashes'])==30
assert strong['independent_review_exit_code']==0 and strong['commands']==[dict(case='fixture',index=0,actual_exit_code=0)]
assert sha(run/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(run/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
assert replay['saved_review_exactly_reproduced']and replay['actual_CPU_replay']
for name,wanted in strong['artifact_hashes'].items():assert sha(run/name)==wanted,name
for name,wanted in plan['source_sha256'].items():assert sha(R/name)==wanted,name
assert summary['complete_elements_checked']==101117952 and summary['pair_max_abs']==0
assert len(summary['rows'])==8 and summary['timing_samples']==96
observed={}
for p in run.glob('*.observations.json'):
    for row in read(p):
        for key,value in row.get('sensors',{}).items():
            if key.startswith(('k10temp/temp','amdgpu/temp'))and type(value)is int:
                observed[key]=max(observed.get(key,value),value)
thermal={name:read(H/name/'result.json')for name in('prepare-thermal','scope-tests-final-thermal',
    'fresh-state-tests-thermal','freeze-thermal','collection-thermal','replay-thermal','analysis-thermal')}
assert all(x['exit_code']==x['child_exit_code']==0 and x['reason']is None for x in thermal.values())
for p in H.glob('*.initial'):
    raw=p.read_bytes();save(p.with_name(p.name+'.raw.json'),dict(encoding='base64',
        original_file=p.name,sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
for p in H.glob('*.before-scope-final'):
    raw=p.read_bytes();save(p.with_name(p.name+'.raw.json'),dict(encoding='base64',
        original_file=p.name,sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
errors=dict(GPU_work_during_preparation_errors=False,
    original_combined_method_actual_exit=read(H/'method-thermal/result.json')['exit_code'],
    initial_scope_retry_actual_exit=read(H/'scope-tests-thermal/result.json')['exit_code'],
    causes=['fresh-state test read the still-open enclosing thermal result',
            'scope retry refused to overwrite the already retained method receipt'],
    final_scope_actual_exit=0,final_fresh_state_actual_exit=0,numerical_or_timing_oracles_changed=False)
save(H/'preparation-errors.json',errors)
decision=('Retain the bit-exact private candidate for original-model qualification. '
          'Actual-mask latency improves at8K/128K/256K but regresses at32K; '
          'identical-mask counterevidence remains. NormalR627 stays selected; '
          'no global default,minimum gain floor or timing-fitted cutoff.')
next_action=('Prepare shared-core private model integration over the existing late-V dispatch regime '
    '(start_pos>=65536),preserving native control and all earlier prefixes. This is an existing '
    'architectural boundary,not an8K/32K timing-fitted cutoff. Keep early-V positive/negative '
    'evidence and identical-mask regressions;trace actual model selection and compare complete '
    'PP2048/chunk2048/TG128 C1AR corpus walks before any normal admission. MTP remains paused.')
receipt=dict(schema='lie.attention.wave-staging.component.v1',passed=True,
    label=plan['label'],plan_sha256=want,source_base_commit=plan['source_commit'],
    actual_GPU_launch_proven=True,model_inference=False,quality_assessed=False,
    operator_performance_assessed=True,model_performance_assessed=False,
    numerical_class='exact-to-parent',numerical_contract=plan['numerical_contract'],
    complete_array_records=23,complete_elements_checked=101117952,pair_max_abs=0,
    maximum_parent_FP64_abs_error=summary['maximum_parent_FP64_abs_error'],
    maximum_candidate_FP64_abs_error=summary['maximum_candidate_FP64_abs_error'],
    changed_input_graph_replays=3,full_loaded_storage_images=review['images'],
    timing_samples=96,warmup_samples=32,measured_samples=64,timing_cells=summary['rows'],
    cells_faster_in_both_orders=summary['cells_faster_in_both_orders'],
    workload_actual_exit=0,remote_review_actual_exit=0,foreground_driver_actual_exit=0,
    exact_CPU_replay_actual_exit=0,exact_saved_review_reproduced=True,artifact_hashes_verified=30,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    admission=read(run/'admission.json'),driver_elapsed_s=driver['elapsed_s'],external_scans=2,
    external_scans_precede_CPU_replay=True,later_external_scan_claimed=False,
    observed_remote_peaks_mC=observed,local_thermal_results=thermal,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
    future_grant=False,production_default_changed=False,normal_selected='build/q2-ssm-lds-layout-normal-r627',
    MTP_paused=True,minimum_gain_threshold=None,context_cutoff_fitted=False,
    performance_admitted=False,decision=decision,next=next_action,goal_complete=False,
    preparation_errors=errors,collection_transport=v['collection_transport'],
    raw_archive_bytes=(run/'arrays.bin').stat().st_size,source_sha256=plan['source_sha256'],
    evidence_sha256={str((H/name).relative_to(R)):sha(H/name)for name in('window-plan.json',
        'verification.json','independent-exact-CPU-replay.json','timing-summary.json','external-check.json',
        'actual-window-driver-result.json','preparation-errors.json')})
report=D/'ATTENTION-WAVE-STAGING-R639.md'
lines=['<!-- SPDX-License-Identifier: MIT -->','# R639: actual wave-owned K staging GPU comparison','',
    'The complete 23-record GPU fixture and independent review pass. All101,117,952',
    'output elements are identical bit for bit. Both complete loaded images,three',
    'changed-input graphs,30artifact hashes,two external retirement scans and exact',
    'saved CPUreview pass. Actual fixture/review/driver exit0;no GPUcommand rerun.','',
    decision,'','## Complete operator latency','',
    'Same frozen resident Q/K/V/masks in both arms,2048rows per timed cell. Each',
    'cell retains four warmups and two ABBA blocks:four measured samples per arm.',
    'Device-event times include the complete compaction,K/V,softmax and output',
    'kernel. Transfers,reference evaluation and archive writing are outside timing.',
    'Negative latency change means faster;these are milliseconds,not model tok/s.','',
    '| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster adjacent pairs |',
    '|---:|---|---:|---:|---:|---:|---:|---:|']
for row in summary['rows']:
    lines.append(f"| {row['depth']} | {row['mask']} | {row['parent_ms']:.6f} | {row['candidate_ms']:.6f} | {row['latency_delta_percent']:+.6f}% | {row['orders']['AB']:+.6f}% | {row['orders']['BA']:+.6f}% | {row['candidate_faster_pairs']}/4 |")
lines+=['','AB and BA are separate adjacent-order strata across both ABBA blocks;all',
    'four individual pair deltas and each arm range/wall mean are retained in the',
    'machine-readable receipt. There is no pooled mean across different mask/depth',
    'workloads and no omitted negative cell. [All96samples](ATTENTION-WAVE-STAGING-R639-SAMPLES.csv).','',
    '## Numerical and implementation scope','',
    'Native four-query packing,K/V reuse,tile order,masks/tails and floating-point',
    'expressions are unchanged. Only K packet ownership and its loop-entry wave',
    'synchronization change. The post-K and other shared-buffer barriers remain.',
    'Static block-barrier sites fall7to6;usedVGPR increases3,extra instruction',
    'packets remain,and LDS/scratch are unchanged. The experiment isolates this',
    'staging axis;it does not isolate barrier cost from register/address/coalescing',
    'effects or measure physical DRAM bandwidth/occupancy. No precision narrowing',
    'is introduced. Existing native WMMA operand conversions remain baseline behavior.','',
    f"Maximum native/candidate error to the retained C++FP64 witnesses is {summary['maximum_parent_FP64_abs_error']:.17g} / {summary['maximum_candidate_FP64_abs_error']:.17g}.",
    'The independent Python formula verifies every saved witness within1e-11.',
    'This establishes the frozen component contract,not original-F32 fidelity,',
    'original-model throughput,ordinary-AR gain or Terminal Bench/task quality.','',
    '## Decision and next model gate','',next_action,'',
    'The late-V follow-up remains private and must price actual model mask',
    'distributions,including reuse-heavy cases that regressed here. No timing-fitted',
    'context cutoff is introduced. Small positive results remain eligible;the',
    'opposing evidence prevents a global component-level default claim.','',
    '## Closure and preserved preparation errors','',
    f"Run `{plan['label']}`, plan SHA256 `{want}`.",
    f"Strong SHA256 `{v['strong_sha256']}`; release SHA256 `{v['release_sha256']}` at `{release['released_at']}`.",
    f"Actual driver {driver['elapsed_s']:.3f}s. Sampled remote CPU/GPU peaks66.000/62.000C;limit100C.",
    'Two external scans verify owned PID/start/groups absent,KFDempty,unchanged',
    'boot/model metadata and exact registry/release links. Scans precede CPUreplay;',
    'no later scan claimed. Owner-waived leases=[]/ports=[];no waived check or',
    'future grant. No own GPUjob remains. NormalR627selected,MTPpaused.','',
    'The initial combined CPUmethod test and a receipt-collision retry exited1',
    'before remote admission;their exact logs/sources remain. Separately completed',
    'scope/fresh-state tests then passed56/16rejecting controls. No GPUwork,',
    'numerical bound or timing measurement was repeated or changed for those errors.','',
    f"The full1,086,929,404-byte array archive is retained locally/remotely and in the {v['collection_transport']['archive_bytes']:,}-byte lossless compressed archive.",
    f"Compressed archive SHA256 `{v['collection_transport']['archive_sha256']}`.",
    'Executable/device images/full arrays stay in retained local evidence;their',
    'hashes,small logs,all samples and the full result receipt are source-controlled.','',
    '[Result receipt](../../../../../development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json).',
    '[Frozen scope and initial failures](ATTENTION-WAVE-STAGING-COMPONENT-R639-PLAN.md).']
report.write_text('\n'.join(lines)+'\n')
receipt['report_sha256']={str(p.relative_to(R)):sha(p)for p in(report,D/'ATTENTION-WAVE-STAGING-R639-SAMPLES.csv')}
rp=R/'docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json';save(rp,receipt)
cp=E=H.parent/'CURRENT.json';current=read(cp)
current['previous_latest_release_before_R639']=current['latest_release']
current['latest_release']=dict(label=plan['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],released_at=release['released_at'],workload_passed=True,
    actual_launch_exit=0,independent_retirement_verified=True,external_passed=True,status='closed_released_and_CPU_replayed')
current['latest_actual_release']=dict(current['latest_release']);current['latest_remote_window']=dict(current['latest_release'])
current['active_runtime']=current['active_gpu_window']=None;current['owned_gpu_work_remaining']=False
current['r639']=dict(status='GPU_BIT_EXACT_TIMINGS_MIXED_PRIVATE_MODEL_FOLLOWUP_PENDING',
    receipt=str(rp.relative_to(R)),receipt_sha256=sha(rp),plan_sha256=want,
    GPU_used=True,model_inference=False,artifact_hashes_verified=30,external_scans=2,
    complete_elements_checked=101117952,exact_saved_review_reproduced=True,
    decision=decision,next=next_action,normal_default_changed=False)
for key in('next','next_action','next_CPU_action','current_work','next_available_safe_action'):current[key]=next_action
current['latest_test_visibility']='R639 actual GPU attention comparison complete:101117952bit-exact elements,all8timing cells/96samples,30hashes/exact CPUreplay/external scans;private retained,no default'
current['latest_completed_block']=current['last_completed_block']='R639 complete GPU attention qualification with mixed operator timing;all raw data/closure verified'
current['current_goal_turn_classification']='progress: R638 HIP implementation/CPU/static gates,then R639 actual full GPU numerical/graph/module/timing qualification,exact CPU replay and retirement;retained small positives and opposing cells'
current['goal_achieved']=current['goal_complete']=False;save(cp,current)
keep_path=R/'build/KEEP-CURRENT.json';keep=read(keep_path)
keep['last_closed_gpu_window']=dict(current['latest_release'])
keep['qualified_private_attention_wave_staging_R639']=dict(evidence_root=str(H.relative_to(R)),
    receipt=str(rp.relative_to(R)),raw_archive=str((run/'arrays.bin').relative_to(R)),
    compressed_archive=str((H/'collected.tar.zst').relative_to(R)),
    private_model_followup_pending=True,normal_default_changed=False)
for path in(run/'arrays.bin',H/'collected.tar.zst'):
    keep['files'][str(path.relative_to(R))]=sha(path)
save(keep_path,keep)
save(H/'publication.json',dict(passed=True,receipt=str(rp.relative_to(R)),receipt_sha256=sha(rp),
    actual_GPU_launch_proven=True,model_performance_assessed=False,default_changed=False,goal_complete=False))
print(json.dumps(dict(passed=True,receipt_sha256=sha(rp),timing_cells=8,model_performance_assessed=False,
    actual_mask_gains=[dict(depth=x['depth'],latency_delta_percent=x['latency_delta_percent'])for x in summary['rows']if x['mask']=='retained-actual-ordinal0'],
    normal_default_changed=False)))
