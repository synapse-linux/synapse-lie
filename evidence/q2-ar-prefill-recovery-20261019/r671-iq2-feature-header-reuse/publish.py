# SPDX-License-Identifier: MIT
"""Keep current-parent preparation distinct from historical and runtime results."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):p.write_text(json.dumps(value,indent=2)+'\n')
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']
t=read(H/'build-thermal/result.json');assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in b['objects'].values():assert sha(R/pin['path'])==pin['sha256']
for role in ['control','candidate']:assert sha(R/b[role]['image']['path'])==b[role]['image']['sha256']
old=R/'config/q2-iq2-prefill-scale-reuse-source.json';history=read(old)
assert history['mechanism'].startswith('Reuse the IQ2 block-scale header over four K stages')
intake=dict(passed=True,GPU_used=False,current_source='kernels/hip/qwen_flash/iq2_paired_owner.inc',
    current_route_observation=dict(path=str((E/'r670-current-iq2-route-capture/analysis.json').relative_to(R)),sha256=sha(E/'r670-current-iq2-route-capture/analysis.json')),
    stage_intake=dict(path=str((E/'r663-current-phase-intake/intake.json').relative_to(R)),sha256=sha(E/'r663-current-phase-intake/intake.json')),
    observed_current_wide_ms_per_chunk2048=129.62194225,
    prior_scale_source=dict(path=str(old.relative_to(R)),sha256=sha(old),mechanism=history['mechanism']),
    prior_model_result=dict(path='docs/Q2-NATIVE-SCALE-CURVE.md',sha256=sha(R/'docs/Q2-NATIVE-SCALE-CURVE.md'),
        summary='Historical generic scale reuse lost six of eight model depths;128K1127.232versus1157.600PP. Not promoted.'),
    current_instance_distinct=b['historical_scale_reuse']['distinction'],
    unchanged_R349_paired_wave_replay_not_repeated=True,
    axis='Current wide128 compact-prefetch raw F16 header lifetime only;BN64tail unchanged',
    source_pricing=b['source_pricing'],performance_assessed=False,quality_assessed=False)
write(H/'intake.json',intake)
report=D/'IQ2-FEATURE-HEADER-REUSE-PREPARATION-R671.md'
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# R671: current IQ2 wide128 header-reuse preparation

The private current-parent variant builds and passes CPU/static checks. It
has no GPU numerical, graph, complete-operator timing or model PP/TG result.
Normal R654 remains selected; MTP optimization remains paused.

## Measured motivation and historical counterevidence

The current R662/R663 trace charges 129.621942 ms per chunk2048 to the selected
IQ2 wide128 producer (48 calls). R670 actually captures its current first-2K
route envelope: 7023 wide descriptors plus 10050 unchanged native64 tails.
Every count/state/map is equal to R347 for this prefix. The previously tested
R349 paired-wave instance is not repeated or relabelled as missing work.

This header-reuse mechanism is historical, not a new algorithm. The old
generic 64-feature body cached a widened F32 header during fetch-side decode.
Its component was positive but the subsequent model comparison lost six of
eight depths, including 1127.232 versus 1157.600 PP at 128K. Preserve that
counterevidence. The current 128-feature/eight-wave compact-prefetch owner has
a different reconstruction and register lifetime. Requalify its actual parent;
do not transfer either the old gain or the old model regression to this body.

## One private change

Each IQ2 superblock stores one original F16 header for eight K32 code groups.
The two group lanes advance through four BK2 stages in the same superblock.
The current source reloads the same header each stage. The candidate refreshes
the existing raw-half prefetch slot only when `kb0 & 7 == 0`. The initial fetch
initializes it; commit consumes it before the next fetch. It adds no current-
stage buffer. Widening, scale multiplication and half rounding remain in the
original commit expression. There is no new quantization or weight copy.

Codes/signs/magnitudes, activation rounding, ordered K16 products, F32
accumulation, SwiGLU, input/output maps, tails, grid and barriers are unchanged.
Only the reached BN128, M640/K2560, 128-feature, 256-thread body is permitted.
The private entry reuses the existing C17 borrowed-buffer/shape validation.
Compilation without explicit qualification, for BN64 or with another private
axis is refused. No production option, selector or model caller is added.

| Logical source requests per feature CTA | Current | Candidate |
|---|---:|---:|
| Code bytes | 163840 | 163840 |
| Scale-header bytes | 40960 | 10240 |
| Total weight requests | 204800 | 174080 |

For R670's 7023 wide descriptors and five feature CTAs each, the proposed
reduction is 1078732800 logical header-request bytes. This is not physical
DRAM traffic, a bandwidth ceiling, or a predicted speedup. Original allocation
sizes and unique stored weights do not shrink. Refresh control flow and header
lifetime can cost more than the repeated cached loads they replace.

## Actual local checks

Two focused CTests pass normally and with ASan/UBSan/LeakSanitizer. The integer
pipeline checks all 65536 raw-half patterns across 40 stages/two projections/
two group lanes: 10485760 comparisons per mode. Three wrong refresh schedules
are rejected. This is integer transport/pipeline evidence, not GPU arithmetic.

Ordinary, previous wave-output, half-stage and global32 preprocessing tokens
are unchanged. The actual compiled control reproduces the selected R654
wide128 function's complete instruction bytes, full metadata and both tables.
Candidate codes/sign tables, 12 arguments, wave32, LDS, scratch, WMMA and CTA
barrier inventories agree. All three selected normal executables are unchanged.
Both HIP objects compile locally with GPU visibility masked and one build job.
The three expected nonzero compiler refusal exits and logs are retained.

| Static resource | Current control | Private candidate |
|---|---:|---:|
| Instruction packets | 2367 | 2374 |
| VGPR / SGPR | 232 / 36 | 232 / 36 |
| LDS bytes | 34944 | 34944 |
| Scratch bytes | 0 | 0 |

There are still four static 16-bit header-load sites: two initialize the
pipeline, two sit behind refresh control flow. Static site counts do not
measure dynamic executions or latency. No occupancy or physical-bandwidth
improvement follows from unchanged register/LDS resources. Build/test/audit
exit0; local CPU peak 78.125 C under the 98 C build margin.

The first publication verifier expected an older human-readable CTest summary
and exited1. Its source and log are retained. The corrected verifier reads both
saved per-test JSON records and pass statuses; no numerical code or test rerun
was needed. This reader failure is separate from the three expected compiler
refusals and from GPU qualification, which remains pending.

## Required next gate

Extend the existing same-feature mixed-route qualifier with an explicit
header-reuse identity. Reuse these exact numerical objects without rebuilding.
Bind the unchanged current native64 tail and the R670 48-map envelope; require
complete arrays and independent original-IQ2 FP64, guards/nonpadded tails,
changed-input graph replay, actual graph arguments and complete loaded images.
Then compare both orders of complete wide-before-tail operators, retaining
warmups and every signed sample. No gain floor or fitted context cutoff.
Only a supported component proceeds to a separately frozen matched canonical
PP2048/TG128 model comparison, including unchanged-path and whole-model guards.

No new .157 stage, GPU request, lease, waiter, reservation or frozen GPU scope
occurs in R671. Latest owned release is R670; no present free-device claim is
inferred from that historical receipt. A fresh bounded plan and live checks
remain required. Owner-waived leases/ports stay empty; no future grant.
The 2300 PP / 37 ordinary-AR goals remain open.

[Current actual route capture](IQ2-CURRENT-ROUTE-CAPTURE-R670.md).
[Historical scale reuse and model regression](../../../../../Q2-IQ2-PREFILL-REUSE.md).
''')
provenance=dict(schema='synapse-lie.qwen-iq2-feature-header-reuse.v1',SPDX_License_Identifier='MIT',
    upstream='https://github.com/gufo-org/gufo',upstream_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    notice='third_party/gufo-NOTICE',shared_body='kernels/hip/qwen_flash/iq2_paired_owner.inc',
    reference_algorithm='Original paired IQ2 gate/up projection and ordered SwiGLU',
    candidate_entry='lie_qualify_iq2_feature_header_reuse',axis='Raw half header lifetime over four BK2 stages',
    source_sha256=b['source_sha256'],CPU_tests_passed=True,compiled=True,
    GPU_numerical_qualified=False,model_caller_connected=False,performance_qualified=False,default_selected=False,
    historical_mechanism_and_negative_preserved=True,no_new_weight_format=True)
provenance['SPDX-License-Identifier']=provenance.pop('SPDX_License_Identifier')
write(R/'third_party/gufo/qwen-iq2-feature-header-reuse.json',provenance)
receipt=dict(passed=True,GPU_used=False,CPU_only=True,normal_default_changed=False,
    build_result_path=str((H/'build-result.json').relative_to(R)),build_result_sha256=sha(H/'build-result.json'),
    intake_sha256=sha(H/'intake.json'),report_path=str(report.relative_to(R)),report_sha256=sha(report),
    control_function_exact=True,source_requests_not_physical_traffic=True,
    GPU_numerics_pending=True,complete_operator_timing_pending=True,model_PP_TG_pending=True,
    goal_complete=False,future_grant=False)
write(R/'docs/development/validation/qwen-iq2-feature-header-reuse-preparation-2026-10-31.json',receipt)
def prepend(path,text):
    before=path.read_text();assert text not in before;path.write_text(text+before)
link='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/'+report.name
rd=R/'README.md';s=rd.read_text();needle='# Synapse LIE\n\n';assert needle in s
rd.write_text(s.replace(needle,needle+f'''[R671 current IQ2 header-reuse preparation]({link})
builds a private variant over the exact selected wide128 control. Two CPU /
sanitizer tests, three expected compiler refusals and complete ISA/ABI/table
checks pass. Resources remain 232 VGPR / 34944 LDS bytes / zero scratch;
seven static instructions are added. GPU arrays, timing and model PP/TG are
pending. The historical model regression remains explicit; no default change.

''',1))
prepend(R/'docs/PROGRESS.md',f'''## 2026-10-31 — R671 current-parent IQ2 header lifetime implemented

One private change reuses original raw-half headers over four BK2 stages in
the selected 128-feature wide producer. Original arithmetic and native64 tails
stay unchanged. This requalifies a historical mechanism against a distinct
current compact-prefetch owner; the old six-of-eight-depth model regression
is preserved, not assumed resolved. No new weight layout or copy is introduced.
Two actual CPU/sanitizer CTests (10485760 integer comparisons each), three
refresh mutants and three expected compiler refusals pass. Both local HIP
objects compile; selected control bytes/full metadata/tables are exact.
Candidate 2374 versus 2367 packets; both 232VGPR/36SGPR/34944LDS/zero scratch.
GPU numerical/graph/image/mixed timing and model PP/TG remain open. No .157
stage or default change; latest release R670, MTP paused, broader targets open.
[Source, exact checks and remaining gate](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report.name}).

''')
prepend(R/'docs/COORDINATION.md','''## 2026-10-31 — R671 local IQ2 header-reuse preparation only

Local GPU-masked HIP compilation, C17 sanitizer/pipeline tests and static
ISA/image checks only. No new .157 request, stage, GPU/model work, lease,
waiter, reservation or frozen GPU scope. Latest actual owned release remains
R670; its historical receipt does not establish current device availability.
The private current-parent variant needs a separately frozen bounded numerical
scope with live checks before GPU work. Owner-waived leases=[]/ports=[] remain;
no waived action or future grant. Normal R654 selected, MTP optimization paused.

''')
prepend(R/'docs/reference/ABI.md','''## 2026-10-31 — private IQ2 wide-header lifetime probe

The R671 qualifier-only entry preserves the existing C17 routed request and
borrowed binding contract, twelve numerical arguments, wave32/256threads and
the current wide128 geometry. The raw F16 header survives four BK2 fetches;
commit consumes it before the next fetch. No production ABI or selector changes.
Current control bytes/full metadata and other preprocessing modes are exact.
CPU transport and compiler checks do not qualify GPU arrays/graphs or timing.

''')
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=road.read_text()
needle='- [ ] Use that current envelope for a distinct material work/byte reduction;'
addition='''- [x] R671 current-parent raw-half header reuse implemented privately: two
      CPU/sanitizer CTests, 10485760 transport comparisons per mode, three bad
      refresh schedules/three compiler refusals, exact selected control ISA/ABI
      and unchanged normal executables. Historical scale-reuse model regression
      preserved; current compact-prefetch/eight-wave instance is distinct.
- [ ] Qualify this exact R671 object in the complete same-feature mixed-route
      GPU fixture before model timing or normal selection. Arrays/FP64/guards,
      graphs/arguments/images, unchanged tails and both-order timings required.
'''
assert needle in s;road.write_text(s.replace(needle,addition+needle,1))
tests=D/'LATEST-EXPERIMENT-TESTS.md';s=tests.read_text();needle='|---|---|---|---|\n';assert needle in s
tests.write_text(s.replace(needle,needle+f'| R671 current IQ2 header lifetime |Two CPU/sanitizer CTests, 10485760 integer comparisons per mode, three refresh mutants and three compiler refusals, exact selected control ISA/ABI/tables|Not yet run; no GPU scope frozen|No t/s or default change; [private preparation]({report.name})|\n',1))
c=read(E/'CURRENT.json');assert c['latest_release']['label']=='lie-current-iq2-route-capture-20261031-r670'
c.update(latest_completed_block='R671 actual local current-parent IQ2 raw-half header reuse:two CPU/sanitizer CTests,three refresh mutants/three compiler refusals,HIP control/candidate objects,exact selected control ISA/ABI/tables.No GPU numerical/timing or default change.',
    current_goal_turn_classification='progress:current-parent private numerical change implemented,compiled and statically/CPU-verified;old model counterevidence retained',
    current_work='R671 exact-object mixed-route GPU qualification remains next;normal R654 selected,MTP optimization paused.',
    next='Prepare the existing same-feature mixed-route qualifier for the exact R671 header-reuse object,using R670 current48maps and unchanged native64tail.Complete GPU arrays/FP64/graphs/images and both-order timing before canonical PP2048/TG128 model comparison.No unchanged historical retry or default admission.',
    r671=dict(passed=True,CPU_only=True,GPU_used=False,validation='docs/development/validation/qwen-iq2-feature-header-reuse-preparation-2026-10-31.json',
        candidate_object=b['objects']['candidate'],GPU_numerical_qualification_pending=True,model_PP_TG_pending=True),
    goal_achieved=False,owned_gpu_work_remaining=False,runtime=None,active_runtime=None,active_gpu_window=None)
write(E/'CURRENT.json',c)
print(json.dumps(dict(published=True,GPU_used=False,current_instance_only=True,normal_default_changed=False)))
