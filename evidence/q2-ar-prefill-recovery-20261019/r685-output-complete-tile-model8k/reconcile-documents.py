# SPDX-License-Identifier: MIT
"""Publish actual model coverage without changing frozen experiment inputs."""
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())
result = read(H / 'result.json')
assert result['decision'] == 'RETAIN_NORMAL_MODEL_PP_REGRESSION'
report = 'OUTPUT-COMPLETE-TILE-MODEL8K-R685.md'
relative = 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/' + report

def prepend_once(path, marker, text):
    old = path.read_text()
    if marker in old:
        return
    if path.name == 'README.md':
        prefix = '<!-- SPDX-License-Identifier: MIT -->\n# Synapse LIE\n\n'
        assert old.startswith(prefix)
        path.write_text(prefix + text + '\n' + old[len(prefix):])
    else:
        path.write_text(text + '\n' + old)

prepend_once(R / 'README.md', 'R685 actual complete-tile model result', f'''[R685 actual complete-tile model result]({relative}):
PP2048/TG128 C1 AR corpus-walk 2K–8K completes with all eight commands,
147 hashes, exact saved CPU replay and retirement checks passing. Aggregate
prefill 1617.580→1614.767 tok/s (−0.173863%); all four contexts regress in both
AB/BA pairs. The private variant stays OFF; normal R654 remains selected.
R683's isolated operator improvement is preserved, with its model gate now
completed by this negative result. [Latest test index]({relative.rsplit('/', 1)[0]}/LATEST-EXPERIMENT-TESTS.md).
''')
prepend_once(R / 'docs/PROGRESS.md', 'R684/R685 shared output integration', f'''## 2026-10-31 — R684/R685 shared output integration and actual model test complete

R684 connects the exact R682/R683 numerical object through the shared C17
model entry. Twelve focused CPU/sanitizer tests, 13 CMake refusal controls,
actual public-target object producers, three client links and all 37 normal
images plus the exact qualified image pass. Initial producer-rule failure
and actual exit1 are retained; this is an incremental build, not a clean build.

R685 completes two separate profiles, two warmups and four original-Q2 C1 AR
PP2048/chunk2048/TG128 ABBA walks through physical 2K/4K/6K/8K. All eight
commands/preflights/review/driver exit0; all147 hashes, full outputs, selected
images, exact saved CPU replay and two external retirement scans pass. Actual
trace replaces all144 target calls, with unchanged other prefill sequences.
PP1617.580→1614.767 tok/s (−0.173863%); AB/BA −0.114630/−0.233013%, all eight
context/order pairs negative. AR27.7744→27.7596 is an unchanged-dispatch guard
with opposing order signs. Private OFF, normalR654 retained; no gain floor.

Signed diagnostic target +7.155984ms, other kernels +8.702420ms and full span
+16.764236ms close exactly with gap/overlap and zero residual. The remaining
35 target calls also regress in every chunk; a first-dispatch-only cause is
unsupported. Hardware/cache cause remains unmeasured; isolated event timing
and model kernel intervals have distinct scopes. Reconcile real producer,
operand and stream conditions before retrying this leaf, rather than repeat
it unchanged through256K. Larger P01/P05/PP/AR goals remain open; MTP paused.
CPU/GPU peaks78.125/79C;265.431s original driver, no restart or owned GPU job.
[Every rate, sample, test and closure]({relative.removeprefix('docs/')}).
''')

p = D / 'LATEST-EXPERIMENT-TESTS.md'
text = p.read_text()
text = text.replace('[Latest complete original-model test](IQ2-HEADER-REUSE-MODEL8K-R677.md);',
                    '[Latest complete original-model test](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md);')
needle = '| R683 exact-shape output GPU |'
if '| R685 actual complete-tile model |' not in text:
    index = text.index(needle)
    text = text[:index] + '''| R685 actual complete-tile model |205 method/22 fresh-state controls, exact saved CPU replay and independent integer-duration publication verification|Two8K profiles, two warmups, four ABBA walks; all8commands/review/driver0, 147hashes, outputs/images/two scans pass|PP1617.580→1614.767(−0.173863%), all4contexts/bothorders negative; privateOFF, normalR654 retained. [Every rate and sample](OUTPUT-COMPLETE-TILE-MODEL8K-R685.md)|
| R684 shared C17 output caller |12 CPU/sanitizer tests, 13 public-CMake refusals, actual target imports/host compiles, three links/38 images exact|Actual model verification completed by R685; no GPU run at preparation itself|R683 positive operator is connected; R685 model counterevidence retained, no normal change|
''' + text[index:]
text = text.replace('Retained for model gate; [all tests and samples](OUTPUT-FIXED-R683.md)',
                    'Model gate completed by negative R685; operator positive retained. [All operator tests and samples](OUTPUT-FIXED-R683.md)')
text = text.replace('R662 is the latest private model comparison;R655 below remains selected normal-delivery evidence.',
                    'R685 above is the latest private model comparison; R655 below remains selected normal-delivery evidence.')
p.write_text(text)

p = R / 'docs/development/REFACTORING-ROADMAP-2026-10-14.md'
text = p.read_text()
old = '''- [ ] Connect the exact qualified complete-tile object through the shared C17
      owner, preserving all normal R654 images and native AR/tail paths. Then
      measure matched PP2048/TG128 C1 AR corpus walk before default selection.
'''
new = '''- [x] R684 connects the exact qualified complete-tile object through the shared
      C17 owner. Twelve CPU/sanitizer tests,13 public-CMake refusals,actual
      target imports/host compiles,three links and38 images pass;failure retained.
- [x] R685 actual PP2048/TG128 C1 AR2K..8K ABBA:8commands/review/driver0,
      147hashes,144 selected calls/full outputs/images/exactCPUreplay/two scans
      pass. PP−0.173863%,all8context/order pairs negative:privateOFF,normalR654.
      R683 isolated positive preserved;this leaf's model gate is complete.
- [ ] Reconcile actual producer/operand/stream conditions with the isolated
      fixture before another trial of this leaf. Signed trace ledger closes;
      remaining35calls regress in all4chunks,not only the first dispatch.
      No unchanged256Kretry or fitted context cutoff;hardware cause unmeasured.
'''
if old in text:
    text = text.replace(old, new, 1)
else:
    assert 'R685 actual PP2048/TG128' in text
p.write_text(text)

prepend_once(R / 'docs/COORDINATION.md', 'R685 actual shared output FINE', '''## 2026-10-31 — R685 actual shared output FINE

Run `lie-output-complete-tile-model8k-20261031-r685`, plan
`b35a8e065225fa38f142faba48f6c54cdf8b59beb3b127902e6741386c9009dc`.
All eight model commands, masked preflights, frozen reviewer and driver exit0.
147 artifact hashes, exact saved CPU replay and two external scans pass.
Strong `5632fa02d195a1710bca362ebe85dc1c7b18c25c7f1aef6b9eca0fd9c501ff4c`;
release `01c8edfe2a77a6f23585066b1b4c04625fe7828fa2c19784bfb0c8e8ec634bb6`
at `2026-10-31T20:38:58.881961+00:00`. Owned PID/start/groups absent, KFD empty,
model metadata/boot unchanged, exact registry links. Scans precede CPU replay;
no later scan or waived-lock/port operation claimed. Owner-waived leases=[] /
ports=[]; no owned GPU job, waiter, reservation or future grant. Private output
variant OFF after model PP regression; normal R654 and MTP state unchanged.
New GPU scope requires a fresh frozen plan and live checks. No remote cleanup.
''')

p = E / 'CURRENT.json'
current = read(p)
current['latest_completed_block'] = 'R684 shared C17 integration/12 CPU tests/13 CMake refusals; R685 actual model8K:8 commands/review/driver0,147 hashes/replay/retirement pass. PP-0.173863%,all8pairs negative,privateOFF. R683 isolated positive retained;normalR654 unchanged.'
current['selected'] = 'R654 automatic normal retained. R683 isolated complete-tile positive and R685 model regression both preserved; output private OFF. R680 packed HC OFF; R677 IQ2 model counterevidence retained. MTP optimization paused.'
release = dict(label='lie-output-complete-tile-model8k-20261031-r685',
    plan_sha256=result['plan_sha256'], strong_sha256=result['strong_sha256'],
    release_sha256=result['release_sha256'], released_at=result['released_at'],
    passed=True, actual_exit_code=0, artifact_hashes_verified=147,
    external_retirement_passed=True, exact_CPU_replay=True, leases=[], ports=[],
    future_grant=False, status='MODEL_FUNCTIONAL_PASS_PP_REGRESSION_PRIVATE_OFF')
for key in ['latest_release', 'latest_remote_window', 'latest_actual_release', 'latest_window']:
    current[key] = release
current['owned_gpu_work_remaining'] = False
current['next'] = result['next']
current['latest_local_preparation'] = dict(label='R684',
    path=str((E / 'r684-output-complete-tile-model-preparation/build-receipt.json').relative_to(R)),
    passed=True, CPU_CTests=12, CMake_refusals=13, GPU_used=False,
    model_followup='R685 actual model gate complete; private OFF')
current['latest_test_visibility']['model'] = relative
current['latest_test_visibility']['model_PP_TG_pending'] = False
current['latest_model_qualification'] = dict(label='R685',
    report='docs/development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json',
    passed=True, normal_promotion=False, all_context_PP_pairs_negative=True)
current['latest_result_commit_reference'] = 'Git history for OUTPUT-COMPLETE-TILE-MODEL8K-R685.md; CURRENT cannot bind its own commit hash.'
p.write_text(json.dumps(current, indent=2) + '\n')

p = R / 'third_party/gufo/qwen-output-fixed.json'
provenance = read(p)
provenance['shared_model_caller_pending'] = False
provenance['original_model_performance_measured'] = True
provenance['shared_C17_caller'] = 'src/models/qwen_output_complete_tile_submit.c:lie_hip_qwen_dense_f16'
provenance['private_CMake_binding'] = 'cmake/qwen-output-complete-tile-model.cmake'
provenance['host_only_residency'] = 'kernels/hip/qwen_flash/output_complete_tile_residency.hip'
provenance['model_qualification'] = 'docs/development/validation/qwen-output-complete-tile-model8k-r685-2026-10-31.json'
provenance['model_result'] = 'PP -0.173863%; every 2K..8K context/order pair negative; private OFF, normal R654 retained'
provenance['first_party_glue_license'] = 'MIT'
p.write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps(dict(passed=True, model_gate_complete=True, normal_changed=False,
    frozen_sources_changed=False, new_GPU_work=False)))
