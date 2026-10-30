# SPDX-License-Identifier: MIT
"""Retain small signed evidence without turning a mixed order stratum into a veto."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

receipt=R/'docs/development/validation/qwen-iq2-weight-address-component-2026-10-30.json'
result=read(receipt);v=read(H/'verification.json');replay=read(H/'remote-full-array-replay.json')
assert result['passed']and v['passed']and replay['passed']and replay['identical_to_frozen_review']
assert result['artifact_hashes_verified']==360
global_cases=result['timings']['global32'];buffer_cases=result['timings']['buffer32']
assert all(t['latency_delta_percent']<0 for t in global_cases.values())
assert sum(t['favorable_pairs']for t in global_cases.values())==9
assert all(t['latency_delta_percent']>0 and t['favorable_pairs']==0 for t in buffer_cases.values())
opposed=[dict(gather=g,order=order,latency_delta_percent=change)for g,t in global_cases.items()for order,change in t['order_strata_latency_delta_percent'].items()if change>=0]
assert len(opposed)==1 and opposed[0]['gather']=='gather1'and opposed[0]['order']=='AB'
decision=dict(passed=True,state='GLOBAL32_SMALL_COMPONENT_POSITIVE_RETAINED_MODEL_GUARDS_PENDING',
    qualification_receipt=str(receipt.relative_to(R)),qualification_sha256=sha(receipt),
    original_publication_decisions=result['decisions'],
    publication_kept_exact=True,frozen_numerical_or_timing_review_changed=False,
    global32=dict(component_positive_retained=True,
        gather_latency_delta_percent={g:t['latency_delta_percent']for g,t in global_cases.items()},
        faster_pairs=9,total_measured_pairs=12,unfavorable_order_strata_retained=opposed,
        all_pairs_faster=False,all_order_strata_faster=False,
        unchanged_tail_profile_drift_retained=True,causal_resource_explanation_established=False,
        model_integration_warranted=True,model_throughput_assessed=False,
        supported_source_axis='Original IQ2_XXS paired BN128 prefill address arithmetic,unchanged BN64tails;no format/value/rounding change'),
    buffer32=dict(component_regression_retained=True,private_OFF=True,
        gather_latency_delta_percent={g:t['latency_delta_percent']for g,t in buffer_cases.items()},
        faster_pairs=0,total_measured_pairs=12,model_integration_warranted=False),
    decision_basis='Both complete gather means improve for global32 and9/12pairs improve. Retain this small positive for an actual shared-model diagnostic gate;the one opposed order stratum remains a guard,not an arbitrary minimum-gain veto. No automatic default or stable all-order/model gain is claimed.',
    minimum_gain_cutoff=None,post_hoc_context_fit=False,unchanged_component_retry_required=False,
    required_next_gate='Bind exact qualified global32body and fallback through current shared C17model caller;verify CPU/sanitizer/ISA/objects/call chain,then separately frozen actual-model images/launches/native output and matched PP2048/TG128 with all overhead.',
    normal_selected_artifact_changed=False,selected_build='build/q2-ssm-q8-buffer-normal-r584',
    new_precision_narrowing=False,quality_assessed=False,MTP_optimization_paused=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    initial_gzip_transfer_exit1_retained=True,resume_zstd_transfer_exit0=True,
    full_array_CPU_replay_unchanged=True,no_extra_GPU_work_for_transport_recovery=True,
    future_grant=False,broader_targets_open=True)
put(H/'decision.json',decision)
path=R/'docs/development/validation/qwen-iq2-weight-address-decision-2026-10-30.json';put(path,decision)
report=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-WEIGHT-ADDRESS-R587-DECISION.md'
with report.open('x')as f:f.write('''<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 address decision — R587

Retain global32as a small complete-operator positive for shared-model diagnostic
integration,without selecting a normal default. Both gather means improve:
222.149774to221.816999ms(-0.149798%)and222.098819to221.961776ms(-0.061703%).
Nine of twelve measured pairs improve. Gather0AB/BAstrata improve0.200498%/
0.099101%;gather1ABloses0.047742%whileBAimproves0.170947%. Every slower sample
and that opposed stratum remain. No arbitrary gain floor or all-order speedup.

The initial publication conservatively labels global32mixed because not every
order stratum wins. That record stays exact. An opposed stratum does not erase
both positive full gather means or9/12positive pairs;carry the small benefit
into the actual-model overhead/guard gate instead of rerunning the same component.
Separate profiles also shift unchanged tail time;no resource/occupancy/DRAM or
causal whole-model explanation follows. Actual model throughput remains unmeasured.

Buffer32loses1.492768%/1.629171%,0/12favorable pairs,and both AB/BAstrata lose.
Keep its qualified negative result private/OFF;do not integrate or retry unchanged.

Both variants pass full raw/numerical/FP64/actual graph/loaded-image contracts,
360hashes and identical saved-array CPUreplay. Original frozen readers,all
arrays and every warm/measured pair remain. First gzip metadata transfer1
times out after180s;error/partial archive stay. A separately owned zstd transfer
finishes in36.063s,followed by the exact original full-array CPUreplay. No GPU
command or checker is rerun/relaxed to repair transport. Five full raw archives
(11,487,047,441bytes total)remain remotely hash-verified;metadata is local.

Next:connect only global32to the current shared C17model caller and preserve
native AR/format/shape/tail fallbacks,with the exact qualified numerical body.
CPU/sanitizer/ISA/call-chain checks precede one fresh actual-model diagnostic
scope with loaded images,launches,complete output and canonical PP2048/TG128.
NormalR584stays selected,MTPpaused,no quality/default/model-speed/futuregrant claim.
[All operator timings and profiles](IQ2-WEIGHT-ADDRESS-R587.md).
''')
cpath=E/'CURRENT.json';c=read(cpath);assert c['selected_build']==decision['selected_build']
c.update(active_gpu_window=None,active_runtime=None,owned_gpu_work_remaining=False,
    latest_completed_block='R587full IQ2raw/mixed/graph/image/operator qualification and exact CPUreplay closed;global32small positive retained,buffer32negative OFF',
    last_completed_block='R587global32component positive retained for model guard gate',
    current_work='Prepare exact qualified global32shared-model diagnostic integration on normalR584;buffer32private OFF,no new model scope yet.',
    next='Global32current C17caller/ISA/CPU-sanitizer integration first;then fresh actual-model gate. No unchanged component retry.',
    next_action='Preserve both positive gather means and opposed order guard;integrate only qualified global32body without weight/value/rounding change. NormalR584until actual model acceptance.',
    next_available_safe_action='CPU/GPU-masked source/binding preparation for global32current shared C17model caller;no new GPUwindow admitted.',
    last_goal_turn_classification='progress: R587complete original-IQ2 GPUqualification,360hashes/exact full-array CPUreplay;small global32positive retained and buffer32negative closed')
c['r587']['decision']=str(path.relative_to(R));c['r587']['decision_sha256']=sha(path);c['r587']['global32_positive_retained']=True;c['r587']['buffer32_private_OFF']=True
cpath.write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,global32_positive_retained=True,buffer32_private_OFF=True,normal_selected_artifact_changed=False)))
