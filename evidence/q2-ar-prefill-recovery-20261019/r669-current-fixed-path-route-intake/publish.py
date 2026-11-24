# SPDX-License-Identifier: MIT
"""Publish current source pricing and diagnostic readiness, without a GPU claim."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=read(H/'build-receipt.json');a=read(H/'intake.json')
assert b['passed']and a['passed']and b['focused_CTests']==4 and b['no_new_GPU_readback_or_sync']
for n,w in b['source_sha256'].items():assert sha(R/n)==w
assert sha(R/b['binary']['path'])==b['binary']['sha256']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
text='''<!-- SPDX-License-Identifier: MIT -->
# R669: current fixed-path cost and route-observer preparation

CPU-only source/closed-trace intake plus an actual local C17/link build. No
new GPU/model request,route capture or performance measurement occurs here.
Normal R654 remains selected and MTP optimization remains paused.

## Fixed-path accounting

The closed R662/R663 diagnostic observes97HC-down,97scalar HC-up/mix and97
SiLU calls per decoded step. Their kernel times are2.955850,3.198119 and
0.102113ms respectively. The separate SiLU is0.298338%of the kernel sum;
its fusion cannot by itself resolve the ordinary-AR performance objective.
This is a scope/cost finding,not a speed prediction or an algorithm veto.

| Reached original-F16 operator | Shape | Weight bytes/call | Calls/step |
|---|---|---:|---:|
| HC down | M320/K10240 | 6,553,600 | 97 |
| HC up | M10240/K320 | 6,553,600 | 97 |

Together these matrices carry1,271,398,400unique logical weight bytes per
observed diagnostic step. Down reads40960unique F32input bytes and publishes
1280F32output bytes/call. The source requests that input for320output rows;
those13,107,200logical bytes are not physical DRAM transactions. Up reuses
the1280-byte low-rank vector across2560hidden features;source requests total
3,276,800bytes/call,with10240mixed-output bytes. Optional injection has
163840F32weight bytes and160partial-output bytes per nonnull call;its actual
call count is not derived here. The current scalar up already fuses the HC
gate/mix/injection,so that fusion is not proposed again as missing work.

The standalone SiLU reads/writes2560bytes/call,248320bytes/step. Eliminating
that pass is a bounded future hypothesis,but its full operator must still
be measured and numerical boundaries preserved. Logical requests,unique
weights and allocation sizes are kept separate. No physical bandwidth
ceiling,occupancy or memory-bound verdict follows from this arithmetic.

## Larger prefill opportunity and evidence gap

The current trace's routed family is375.447917ms/chunk2048(29.431%). Its
selected IQ2 wide128 and native64-tail kernels cost129.621942 and82.127180ms
respectively,48calls each per chunk. Their combined211.749122ms is current
diagnostic attribution,not unprofiled PP. Current source already skips wholly
dead16-row WMMA tiles;that work must not be sold as a new optimization.

R347 retained exact old real counts,expert offsets and descriptor order. Its
many tiny tails exposed why a uniform operator fixture was unrepresentative.
Those counts are historical:later accepted HC/SSM/routed implementations and
current activation-routing state are not proven equal by similar grid totals.
No current histogram or wasted-compute fraction is inferred from that record.
Preserve the historical counterevidence and measure the current envelope.
R349 already reproduced the old mixed-route distribution before the paired-
wave negative result;that historical replay is not missing and is not rerun.

## Existing observer rebound to the current build

The private diagnostic wraps the existing C17 lie_qwen_route_prepare exactly
once after Executor::RouteHints has already waited for counts_ready_. It
serializes512host counts,route state and exact expert-major descriptors.
No extra GPU readback,event,synchronization,numerical kernel,activation capture
or weight copy is introduced. C1/PP2048/512experts/10used/mixed only;48events
maximum with bounded131072-byte records. Original refusal and nonmatching
calls pass through;overflow/log failure fails the diagnostic explicitly.

Four focused CTest groups pass,including normal and ASan/UBSan/LeakSanitizer
independent-encoder/replay/wrapper controls. Counts,state,descriptor corruption,
truncation,invalid streams,overflow and nonmatching/refused inputs are tested.
Only two existing C17 observer objects are compiled. The exact current R654
captured-bench link inputs are reused;all original objects/libraries and all
three normal executables remain hash-identical. Every GPU fatbin byte is
identical;no C++/HIP numerical rebuild occurs. Actual RouteHints disassembly
contains exactly one call to the private wrapper. Original link map/dependency
outputs are redirected to the new owned build directory.

The new diagnostic executable is not selected. Its identity is recorded in
the qualification JSON;masked build-info proves binding only,not inference.
Observed localCPU72C is below98C build margin. No .157 stage/job/lease/waiter/
reservation,new GPU admission,model payload hash or future grant occurs.

## Required next observation

Freeze a separate bounded original-Qwen-Q2 C1 PP2048/TG1 diagnostic against the
latest R668release,with fresh live checks and the same physical input. Collect
all48current count/state/map records,verify each through the independent Python
encoder and original C17 replay,and bind actual current input/output and
loaded numerical images. Serialization invalidates throughput:publish no
PP/TG from this diagnostic. Then choose a distinct reached shape/layout/work
reduction and qualify it on the measured envelope before a model comparison.
The2300PP/37ordinaryAR targets remain open;no easier target replaces them.

[Current phase costs](CURRENT-PHASE-COSTS-R663.md).
[Historical capture and its scope limits](IQ2-ROUTE-CAPTURE.md).
[Latest completed actual GPU test](Q8-PAIRED-TRANSPORT-COMPONENT-R668.md).
'''
(D/'FIXED-PATH-ROUTE-INTAKE-R669.md').write_text(text)
record=dict(schema='synapse-lie.current-fixed-path-route-intake.v1',passed=True,CPU_only=True,GPU_used=False,
    fixed_path_pricing=a['fixed_path_source_pricing'],current_IQ2_prefill=a['current_IQ2_prefill'],
    focused_CTests=4,ASan_UBSan_LeakSanitizer=True,normal_artifacts_and_all_GPU_bytes_unchanged=True,
    current_RouteHints_calls_existing_C17_wrapper_once=True,binary=b['binary'],hip_fatbin=b['hip_fatbin'],
    no_new_GPU_readback_or_sync=True,actual_current_route_metadata_captured=False,
    model_launch_verified=False,performance_assessed=False,normal_default_changed=False,
    historical_envelope_not_relabelled_current=True,MTP_paused=True,future_grant=False,
    evidence_root=str(H.relative_to(R)),next_gate='Fresh frozen actual-model metadata diagnostic with48independently checked records;not a throughput benchmark')
(R/'docs/development/validation/qwen-current-fixed-path-route-intake-2026-10-31.json').write_text(json.dumps(record,indent=2)+'\n')
c=read(E/'CURRENT.json');c['latest_completed_block']='R669 source-priced HC/Q8 fixed-path intake and current R654 C17 route-observer relink:4CPU/sanitizer tests,all original link inputs/normal binaries/fullGPUfatbin exact,actualhostcall verified.No newGPU/model capture or speed claim.'
c['previous_goal_turn_classification']='progress:b78db0ffd actual R668GPU numerical/operator result,exactCPUreplay and closure committed'
c['current_goal_turn_classification']='progress:R669currentfixedpathpricing and C17observer attached to current normal binary,4CPUtests/LSan and exactGPU/link-input checks'
c['last_goal_turn_classification']=c['current_goal_turn_classification'];c['last_goal_turn']=dict(classification='progress',closed=c['latest_completed_block'],goal_complete=False)
c['next']='Freeze a single current-R654 C1PP2048/TG1 route-metadata diagnostic using the R669observer and identical input,against actualR668release. Fresh live gates,all48count/state/map records independently replayed,actualinput/output/images. Timing invalid:do not reportPP/TG or assume old histogram current. Then select a distinct material work/byte reduction from current envelope.'
c['r669']=dict(record,report=str((D/'FIXED-PATH-ROUTE-INTAKE-R669.md').relative_to(R)))
(E/'CURRENT.json').write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,focused_CTests=4,actual_current_route_capture=False,performance_assessed=False)))
