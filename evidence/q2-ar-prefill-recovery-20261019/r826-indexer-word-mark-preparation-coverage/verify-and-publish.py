# SPDX-License-Identifier: MIT
"""Close only the source/C17 preparation; leave HIP and GPU gates explicit."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
R = H.parents[2]
B = R/'build/q2-indexer-word-mark-r826'
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


j = read(H/'analysis.json')
thermal = read(H/'preparation-thermal/result.json')
assert j['passed'] and thermal['exit_code'] == thermal['child_exit_code'] == 0
assert thermal['reason'] is None and max(thermal['peak_c'].values()) <= 98
for name, expected in j['source_sha256'].items():
    assert sha(R/name) == expected, name
assert sha(B/'indexer-word-mark.hip') == j['generated_source_sha256']
commands = read(H/'commands.json')
assert [q['label'] for q in commands] == ['compile-C17-normal','run-C17-normal','compile-C17-sanitized','run-C17-sanitized','compile-header-CXX20','run-header-CXX20']
assert all(q['actual_exit_code'] == 0 for q in commands)
assert read(H/'run-C17-normal.stdout') == read(H/'run-C17-sanitized.stdout') == j['C17_normal_and_ASan_UBSan_LSan1']
assert not j['actual_HIP_compiled'] and not j['actual_CTest_executed'] and not j['GPU_used']
assert j['composition']['inverse_exact'] and j['composition']['block_barriers_preserved']
raw = (B/'indexer-word-mark.hip').read_bytes()
(H/'indexer-word-mark.hip').write_bytes(raw)
write_rows = []
for context in range(2048, 262145, 2048):
    native_clear, candidate_clear = 0, 0
    for t in range(2048):
        complete = (context-2048+t+1)//4
        if complete > 512:
            native_clear += 2050
            candidate_clear += 2050-(complete+31)//32
    write_rows.append(dict(context=context, native_logical_clear_bytes=12*native_clear*4,
                           candidate_logical_clear_bytes=12*candidate_clear*4,
                           removed_redundant_logical_write_bytes=12*(native_clear-candidate_clear)*4))
last = write_rows[-1]
assert last['native_logical_clear_bytes'] == 201523200
assert last['candidate_logical_clear_bytes'] >= 12*2048*2*4
result = dict(passed=True, scope='local source/ISA/C17 preparation only',
    analysis_sha256=sha(H/'analysis.json'), source_sha256=sha(Path(__file__)),
    fixture_binaries={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in
                      [B/'word-normal',B/'word-sanitized',B/'header-cxx20']},
    all_source_pins_reverified=True, synthetic_word_cases_per_mode=2162688,
    synthetic_row_cases_per_mode=512, synthetic_score_values_per_mode=4664320,
    normal_ASan_UBSan_LSan1_and_CXX20_passed=True, CPU_peak_C=max(thermal['peak_c'].values()),
    logical_write_rows=write_rows, physical_traffic_measured=False,
    native_static_atomic_or_sites=sum(v for k,v in j['native_ISA']['instructions'].items() if 'atomic_or' in k),
    native_static_barrier_sites=sum(v for k,v in j['native_ISA']['instructions'].items() if k.startswith('s_barrier')),
    native_full_function_instruction_packets=j['native_ISA']['instruction_packets'],
    source_composition_inverse_exact=True, actual_HIP_compilation=False,
    numerical_GPU_qualified=False, performance_assessed=False,
    normal_provider_or_selector_changed=False, normal_artifact_promoted=False,
    R822_workload_unchanged=True, future_grant=False)
(H/'final-checks.json').write_text(json.dumps(result,indent=2)+'\n')
report = f'''<!-- SPDX-License-Identifier: MIT -->
# Private exact indexer mask word publication: R824–R826

The next private candidate removes redundant mask initialization and per-bit
atomic publication, without changing the actual score/rank algorithm. Every
wave owns one complete32-key word. It combines above-threshold bits with the
lowest-index threshold ties;only words beyond the live key extent are zeroed.
The original all-ones behavior when complete<=budget is retained. Both ballots
execute in every lane before the word-owner branch. All block barriers stay.

One shared C17 inline integer body is compiled for native fixtures and included
by the private HIP source. It has no float operations,type narrowing,model
forward,allocation or callbacks. The GPU enqueue stub reuses existing C17
span/shape validation. Three source substitutions reverse exactly to the pinned
MIT Gufo-derived mark body;histogram window/clipping/refinement bytes are exact.
No production provider/selector is changed. The private kernel is not admitted.

## Actual local results

Normal C17 and ASan/UBSan/LSan1 each pass2162688 word cases and512 complete
synthetic mask rows covering4664320 score-bit inputs. Independent complete-row
sorting preserves descending score bits and lowest-index ties. Empty/bypass,
31/32/33-key tails,capacity endpoints,all-equal/unique/quantized/subnormal-bit
patterns,partial ties,guard words and three wrong-result controls are included.
The identical header also compiles/runs as C++20. CPU peak{result['CPU_peak_C']}C
under98C. These are integer publication fixtures,not GPU threshold/score or
original-model qualification. No local CTest executable is available;no CTest
or HIP compilation is counted. Five changed-source and six metadata controls
refuse malformed inputs. The two instruction-coverage controls refuse a missing
real return/tail and a wrong symbol.

The exact qualified native image is embedded in both R821 clients. Full
ELF-extent disassembly reproduces{j['native_ISA']['instruction_packets']} packets
in{j['native_ISA']['byte_size']} bytes:45VGPR/32SGPR/17456LDS/zero scratch,
wave32/WGP. There are{result['native_static_atomic_or_sites']} static global
atomic-OR sites and{result['native_static_barrier_sites']} static barrier sites.
These are static counts,not dynamic frequency,occupancy or a contention proof.
No current-model loaded-mark-image capture is claimed by this local audit.

At the qualified256K geometry,the native full-clear loop logically writes
{last['native_logical_clear_bytes']} bytes per2048-token chunk across12 sparse
layers. The candidate tail-only clear writes{last['candidate_logical_clear_bytes']}
bytes;{last['removed_redundant_logical_write_bytes']} redundant logical write
bytes are removed. Final output words are still written completely. These
source counts are not measured DRAM transactions or a speedup. Native measured
mark cost79.072625ms belongs to the closed selected R757 control trace.

## Preserved local failures and remaining gates

R824 stops with actual exit1 before C17 compilation because optional YAML was
absent. No dependency is installed. R825 reuses successful native notes and a
restricted dependency-free metadata reader;it stops with actual exit1 because
its negative fixture removes only printed alignment padding,which is valid.
R826 reuses the successful disassembly and corrects only that fixture to remove
real function instructions. Full function bytes remain the checked scope.
Original commands/exit codes/sources are retained;no successful suite or GPU
run was repeated to repair these two local preparation issues.

Next gates,after the existing R822 window releases:actual private HIP compile,
matched ABI/resource/full-image audit,independent complete score/mask/rank/tie/
causal/tail arrays and changed-input graph refresh,then balanced full score+mark
timing across context regimes. Only a qualified positive may reach a separate
original-model phase/context gate and normal delivery. R757 remains selected;
R822 inputs are unchanged. No model throughput,quality gain,promotion or future
GPU grant is implied. MTP optimization remains paused.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r824-indexer-word-mark-preparation/`,
`r825-indexer-word-mark-preparation-retry/`and
`r826-indexer-word-mark-preparation-coverage/` in the same parent directory.
Prepared source SHA256:`{j['generated_source_sha256']}`.
'''
(D/'INDEXER-WORD-MARK-PREPARATION-R826.md').write_text(report)
print(json.dumps({k:v for k,v in result.items()if k not in ['fixture_binaries','logical_write_rows']}))
