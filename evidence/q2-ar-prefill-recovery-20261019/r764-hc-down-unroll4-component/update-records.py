# SPDX-License-Identifier: MIT
"""Reconcile completed measured gates; preserve prior time-stamped evidence."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
h758 = E / 'r758-q8-cu-normal-model256k'
a = read(h758 / 'result.json')
selection = read(h758 / 'normal-admission.json')
hc = read(H / 'result.json')
p = read(H / 'window-plan.json')
assert a['passed'] and selection['passed'] and hc['passed']
assert selection['selected'] == 'R757' and hc['decision'] == 'NUMERICAL_GPU_PASS_OPERATOR_SLOWER_KEEP_OFF'
report = 'HC-DOWN-UNROLL4-COMPONENT-R764.md'
model = 'Q8-CU-NORMAL-MODEL256K-R758.md'


def prepend(path, text):
    old = path.read_text()
    if text.splitlines()[0] not in old:
        path.write_text(text.rstrip() + '\n\n' + old)


latest = f'''## 2026-11-05 — Latest experiments now have actual GPU/model results

| Experiment | Actually executed | Measured result | Disposition |
|---|---|---|---|
| R757/R758 automatic normal Q8 CU |26CTests,8original-model commands,full2K..256K ABBA,148hashes,exact CPUreplay|AR26.570994to26.625397tok/s(+0.204746%);PP1396.401189to1396.688741(+0.020592%)|NormalR757 selected locally;R718 retained|
| R760/R761 HC unroll4, built R762/R763 and tested R764 |10CTests,HIP/full-function audit,120GPU array pairs,216FP64 witnesses,33hashes,exact saved CPUreplay|0.718534867to0.727771859ms/call(+1.285531% latency);2/12pairs faster,both orders slower|PrivateOFF;no model throughput claim|
| R759 attribution |All57current names/213756calls per trace,exact signed ledger|No new speed measurement|Analysis only|

R758 whole-curve AR orders are+0.116921%/+0.292556%. PP orders are
-0.182139%/+0.223729%;the initial negative PP pair is retained,not hidden.
All128ARcontext means improve. Selection is an internal artifact choice after
actual normal-path qualification,not deployment or a new serving/quality test.
[Complete model curve and all768samples]({model}).
[Separate normal artifact receipt](Q8-CU-NORMAL-MODEL256K-R758-ADMISSION.md).

R762's missing reader temporary directory and R763's disassembly-header pathname
comparison failure are retained. All10R763CTests pass;the independent saved CPU
audit proves exact instructions/metadata/images after one header-path correction.
R764's GPU workload and frozen numerical review exit0;the collector's stale reader
filename is corrected only for saved CPUreplay,without another GPUlaunch.
[Full HC numerical tests and every timing pair]({report}).

Both model and HC windows are strongly closed,released and externally checked.
No owned GPUjob remains. MTP stays paused;the overall2300PP/37AR objective and
broader roadmap remain open. Entries below are historical at their stated time.
'''
prepend(D / 'LATEST-EXPERIMENT-TESTS.md', latest)

readme = R / 'README.md'
text = readme.read_text()
start = text.index('[R758 normal-model qualification is running]')
end = text.index('[R750 latest actual SSM GPU test]')
replacement = f'''[R758 normal-model comparison is complete](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{model}):
original Q2 C1AR PP2048/chunk2048/TG128,full2K..256K ABBA. All8commands,
148hashes,exact CPUreplay and external retirement pass. AR+0.204746%,
PPguard+0.020592% with opposing PPorder signs. NormalR757 is selected locally;
R718 remains the control. No deployment or MTP resumption.

[R760/R761 HC preparation now has actual GPU tests](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report}):
10CTests,HIP/ISA audit,120complete array pairs,216FP64 witnesses,guards and
changed-input graphs pass. Complete operator latency worsens1.285531%,so this
variant stays OFF. Build/reviewer/collector failures and CPUrecoveries remain
visible. No owned GPUjob remains;this is not a model speedup.

[R759 current prefill attribution](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/CURRENT-PREFILL-COSTS-R759.md)
accounts for all57reached names and all duration. The next measured hypothesis
must use that current cost table and the retained negatives.

'''
readme.write_text(text[:start] + replacement + text[end:])
progress = f'''## 2026-11-05 — R758 normal model and R764 complete HC GPU gates closed

R758 completes8original-Q2C1AR PP2048/chunk2048/TG128 commands through256K,
all reviews,148hashes,exact CPUreplay and integer-time publication. AR26.570994
to26.625397tok/s(+0.204746%),both whole-curve orders positive;all128context
means improve. PP1396.401189to1396.688741(+0.020592%) has opposing order signs,
so no causal PPgain or statistical noninferiority is claimed. NormalR757 is
selected as the tested local artifact by a separate receipt;R718 retained.

R762/R763actually compile the R760/R761HCcandidate. All10CTests pass inR763;
native function/metadata/descriptor exact,VGPR138to170,scratch0,LDS50688bytes.
R762missing temporary-directory failure andR763review-path digest failure stay
preserved;separate saved CPUartifact audit passes without a rebuild.
R764actualGPU120complete pairs/216FP64/168timed arrays/guards/3changed graphs,
33hashes and unchanged full CPUreplay pass. Latency0.718534867to0.727771859ms
(+1.285531%);2/12pairs faster,both orders lose. PrivateOFF,no model rerun.
The collector's stale reader filename is fixed only in saved CPUpostprocessing.

All windows released and externally checked;no ownedGPUjob,future grant,
model conversion,precision change,installation,tuning,deployment ormerge.
MTPpaused;P01/P05/E/F and2300PP/37ARremain open.
[Full model table](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{model}).
[HC tests and all timings](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/{report}).
'''
prepend(R / 'docs/PROGRESS.md', progress)

for name in ('HC-DOWN-UNROLL4-PREPARATION-R760.md', 'HC-DOWN-UNROLL4-QUALIFIER-R761.md'):
    prepend(D / name, f'''## Actual follow-up completed: R763/R764

The preparation below is now followed by actual HIP compilation,10executed
CTests and complete GPUqualification. Numerical checks pass;operator latency
regresses1.285531% in both orders,so the variant stays OFF. Original failures
and exact saved CPUrecoveries remain visible. No model-throughput gain claimed.
[Complete result and all timing pairs]({report}).
''')
admission = f'''<!-- SPDX-License-Identifier: MIT -->
# R758: separate normal-artifact admission

NormalR757 is selected for subsequent local qualification;R718 is retained.
All26buildCTests and shared C17bench/server/captured composition passed.
The actual normal original-model2K..256KABBA test and exact saved review pass.
Ordinary AR+0.204746%,both whole-curve orders positive,all128context means rise.
PPguard+0.020592% has opposite order signs;PPnoninferiority is not proved.
No gain floor,context fit,discarded sample,new quantization or MTPchange.

Build:`{selection['selected_build']}`.
Captured binary SHA256:`{selection['qualified_candidate_binaries']['captured']['sha256']}`.
Admission SHA256:`{sha(h758 / 'normal-admission.json')}`.
This is an internal choice of already tested artifacts;no build,GPUlaunch,
server deployment/restart,merge,push orfuture grant.

[All model results]({model}). The result'sR718selection field records the state
at publication,before this separate admission;its measurements are unchanged.
'''
(D / 'Q8-CU-NORMAL-MODEL256K-R758-ADMISSION.md').write_text(admission)

roadmap = R / 'docs/development/REFACTORING-ROADMAP-2026-10-14.md'
text = roadmap.read_text()
text = text.replace('- [ ] HIP compile and actual new ISA/resource/ABI audit after R758 closes.',
    '- [x] HIP compile and actual full-function/resource/ABI audit: R762/R763;10CTests pass,original review failure retained and separate saved audit passes.')
text = text.replace('- [ ] Exact-object complete-array/FP64/guard/graph qualification and balanced\n  full-operator timings with model-aligned origins. Keep every sample.',
    '- [x] Exact-object complete-array/FP64/guard/graph qualification and balanced\n  full-operator timings: R764,declared256-byte payload origins in both arms;actual HCmodel origins remain unobserved. All samples retained;candidate1.285531%slower,OFF.')
text += f'''\n### P01/P05 measured follow-up — R758 and R762–R764

- [x] Complete normal Q8 original-model ABBA through256K;148hashes,exact CPUreplay,
  all768samples and signed order/profile ledgers published. AR+0.204746%,both
  orders positive;PPguard+0.020592%,opposing order signs retained.
- [x] Select already qualified normalR757 internally;retainR718control,MTPpaused.
- [x] Execute HCcandidate HIP/10CTests/full-machine audit and complete GPUtest;
  all120arraypairs/216FP64/3graphs pass,but operator loses in both orders,OFF.
- [x] Preserve R762directory,R763review-header andR764collector filename failures;
  corrected saved CPUchecks do not alter frozen failures or rerun GPUwork.
- [ ] Continue a distinct measured hypothesis on dominant current prefill/AR
  families;do not retry unchanged negative HCvariants or add fitted selectors.

The conditional model gate for this HCvariant is unnecessary because its
complete operator is slower. The broader P01/P05/E/F items and2300PP/37AR
target remain open. Earlier live/pending notes above are historical.
[Complete tests and results](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md).\n'''
roadmap.write_text(text)

cpath = E / 'CURRENT.json'
c = read(cpath)
closed = dict(label=p['label'], state='closed_verified', plan_sha256=hc['plan_sha256'],
    strong_sha256=hc['strong_sha256'], release_sha256=hc['release_sha256'], released_at=hc['released_at'],
    actual_GPU_workload_exit_code=0, actual_frozen_review_exit_code=0,
    artifact_hashes_verified=33, external_retirement_passed=True, owned_GPU_work_remaining=False,
    future_grant=False)
for key in ('latest_remote_window', 'latest_release', 'latest_actual_release', 'latest_window'):
    c[key] = closed
for key in ('active_window', 'active_gpu_window', 'active_runtime', 'pending_normal_Q8_model'):
    c[key] = None
c['runtime'] = dict(state='no_owned_work', last_closed=closed)
c['completed_R758_first_pair'] = c.pop('pending_normal_Q8_model_partial_walks', None)
c['latest_actual_model_result'] = a
c['latest_model_qualification'] = a
c['latest_actual_component_result'] = hc
c['latest_accepted_normal_model_result'] = dict(label='R758', passed=True, normal_selected='R757',
    admission_sha256=sha(h758 / 'normal-admission.json'), aggregate=a['aggregate'], report=str((D / model).relative_to(R)))
c['selected'] = 'Normal R757 selected after R758 full256K actual qualification;R718 control retained. HCunroll4 R764slowerOFF,MTPpaused.'
c['selected_normal_build'] = dict(build_root=selection['selected_build'], binaries=selection['qualified_candidate_binaries'],
    archives=selection['qualified_candidate_archives'], qualification='R758', internal_only=True)
c['selected_artifacts'] = dict(binary=str(R / selection['qualified_candidate_binaries']['bench']['path']),
    binary_sha256=selection['qualified_candidate_binaries']['bench']['sha256'],
    selection_receipt=str((h758 / 'normal-admission.json').relative_to(R)), control_retained='R718')
c['latest_canonical_C1_AR_points'] = [dict(context=x['context'], PP_tps=x['PP']['candidate_tps'],
    AR_tps=x['AR']['candidate_tps']) for x in a['per_context']]
c['latest_canonical_C1_AR_points_scope'] = dict(label='R758', build=selection['selected_build'], PP=2048,
    TG=128, chunk=2048, C=1, mode='AR', MTP=False, ctx_start=2048, ctx_max=262144, all_samples_retained=True)
c['normal_Q8_CU_build'].update(normal_model_qualified=True, normal_selected='R757', model_gate='R758')
c['latest_local_qualifier_preparation'].update(actual_followup='R763/R764', HIP_compiled=True,
    GPU_tested=True, operator_timing_measured=True, disposition='SLOWER_OFF', normal_default_changed=False)
c['latest_CPU_completion_result'] = dict(passed=True, model_replay=str((h758 / 'independent-exact-CPU-replay.json').relative_to(R)),
    HC_full_array_replay=str((H / 'remote-full-array-replay.json').relative_to(R)), original_failures_preserved=True)
c['latest_completed_block'] = 'R758 full256K normal-model test and local R757admission;R76310CTests and R764complete numericalGPUqualification close HCpreparation with slower resultOFF.'
c['current_work'] = 'Latest experiments actually GPU/model tested and published;no ownedGPUjob. Distinct next measured hypothesis pending,current cost table R759retained.'
c['next_action'] = 'Use current attribution and retained negatives to choose a distinct phase/shape delivery hypothesis;retain selected R757 and R718control,MTPpaused. No unchanged HCunroll4 model retry.'
c['next_available_safe_action'] = c['next_action']
c['current_goal_turn_classification'] = c['last_goal_turn_classification'] = 'progress: actual R758 full model and R764 complete GPU tests pass numerically;Q8small gainselected,HCslowerOFF;overall target open'
c['last_goal_turn'] = dict(classification='progress', closed=c['latest_completed_block'], goal_complete=False)
c['goal_complete'] = c['goal_achieved'] = False
cpath.write_text(json.dumps(c, indent=2) + '\n')
print(json.dumps(dict(passed=True, selected='R757', no_owned_GPU_work=True, HC_slower_OFF=True)))
