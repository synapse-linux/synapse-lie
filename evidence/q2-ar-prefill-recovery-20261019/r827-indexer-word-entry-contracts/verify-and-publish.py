# SPDX-License-Identifier: MIT
"""Publish actual enqueue-contract results, preserving unexecuted device gates."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R/'build/q2-indexer-word-entry-r827'
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


j = read(H/'analysis.json')
t = read(H/'preparation-thermal/result.json')
assert j['passed'] and t['exit_code'] == t['child_exit_code'] == 0
assert t['reason'] is None and max(t['peak_c'].values()) < 98
assert all(sha(R/name) == digest for name, digest in j['source_sha256'].items())
assert sha(B/'composed/indexer-word-mark.hip') == j['generated_HIP_sha256']
assert sha(B/'entry.inc') == j['entry_sha256']
commands = read(H/'commands.json')
assert all(c['actual_exit_code'] == c['expected_exit_code'] for c in commands)
assert sum(c['actual_exit_code'] == 1 for c in commands) == 5
assert sum(c['actual_exit_code'] == 7 for c in commands) == 4
assert read(H/'run-entry-normal.stdout') == read(H/'run-entry-sanitized.stdout')
assert j['actual_C17_binding_and_source_bound_host_entry']['accepted_bindings'] == 41
assert j['actual_C17_binding_and_source_bound_host_entry']['refused_bindings'] == 32
for name in j['wrong_host_entries_refused']:
    assert (H/('reject-mutant-'+name+'.stderr')).stat().st_size > 0
assert not j['actual_HIP_compiled'] and not j['actual_CTest_executed']
plan = read(H.parent/'r822-q8-compatible-model256k/window-plan.json')
assert all(sha(R/name) == digest for name, digest in plan['source_sha256'].items())
result = dict(passed=True, analysis_sha256=sha(H/'analysis.json'),
    verification_source_sha256=sha(Path(__file__)), commands=len(commands),
    all_expected_actual_exit_codes_preserved=True,
    accepted_bindings_per_mode=41, refused_bindings_per_mode=32,
    actual_C17_validation_and_source_bound_enqueue=True,
    wrong_host_entries_rejected=4, source_CLI_negative_controls=5,
    actual_CTest_executed=False, actual_HIP_compiled=False, GPU_used=False,
    numerical_GPU_qualified=False, performance_assessed=False,
    normal_provider_or_selector_changed=False, normal_artifact_promoted=False,
    same_generated_HIP_as_R826=True, R822_frozen_source_pins_exact=True,
    fixture_binaries={mode:dict(sha256=sha(B/mode/'probe'), bytes=(B/mode/'probe').stat().st_size)
                      for mode in ['normal', 'sanitized']},
    CPU_peak_C=max(t['peak_c'].values()), normal_selected='R757', future_grant=False)
(H/'final-checks.json').write_text(json.dumps(result, indent=2)+'\n')
report = f'''<!-- SPDX-License-Identifier: MIT -->
# Indexer word-publication enqueue contract: R827

The private R826 numerical source is unchanged. Its enqueue-only suffix is
extracted verbatim and compiled as C++20 with the actual shared C17 indexer
span/shape validator. A recorder replaces only the HIP launch macro; it checks
the exact kernel tag, grid/block, shared bytes, stream and all eight numerical
arguments. No GPU kernel or model forward is executed by this host fixture.

Normal and ASan/UBSan/LSan1 each pass 41 accepted and 32 refused bindings.
Coverage includes null, misaligned, short, overlapping and overflowing spans,
row bounds, budget/ratio/capacity limits, first-token overflow and a valid call
after every refusal. Four deliberately wrong entry bodies fail with actual
exit7: removed validation, changed grid, swapped ratio/budget and wrong kernel.
All expected failures retain their original stderr and nonzero command codes.
The complete preparation exits0 in {t['elapsed_s']:.6f}s, peak {result['CPU_peak_C']}C.

The two source tools now support explicit exact reuse for repeated CMake
configuration. Reuse requires exact regular-file bytes and preserves inode
and mtime; it never overwrites. Five malformed/reuse controls correctly exit1.
The default remains no-overwrite. The generated HIP hash stays
`{j['generated_HIP_sha256']}`; only the composition CLI changed after R826,
so this new whole-tool source identity is recorded separately.

The focused standalone CMake project registers five tests, including both
real C/C++ entry modes; assertions remain enabled in release configurations.
No CMake/CTest executable exists locally, so none is counted as executed.
Actual HIP compilation, device launch/error propagation, complete numerical
score/mask/rank arrays, changed-input graphs and balanced full-operator timing
remain open. The recorder does not qualify model selection or device numerics.

The existing R822 GPU scope and all 17 frozen source pins are unchanged.
R757 remains selected, MTP optimization paused. After R822 releases, a new
predecessor-bound private HIP build and static resource/image gate can precede
the complete GPU qualification. No extra GPU admission or future grant exists.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r827-indexer-word-entry-contracts/`
contains the source recipe, actual command codes, ordinary/sanitizer outputs,
negative-control stderr, thermal record, analysis and final checks. Original
R824/R825 preparation failures remain preserved in their separate directories.
'''
(D/'INDEXER-WORD-ENTRY-CONTRACT-R827.md').write_text(report)
path = H.parent/'CURRENT.json'
current = read(path)
current['indexer_word_entry_contract_r827'] = dict(
    passed=True, evidence=str((H/'final-checks.json').relative_to(R)),
    analysis_sha256=sha(H/'analysis.json'), source_bound_enqueue_and_real_C17=True,
    normal_ASan_UBSan_LSan1_passed=True, accepted_bindings_per_mode=41,
    refused_bindings_per_mode=32, wrong_host_entries_rejected=4,
    generated_HIP_unchanged=True, actual_CTest_executed=False,
    actual_HIP_compiled=False, numerical_GPU_qualified=False,
    performance_assessed=False, private_default_off=True,
    normal_selected='R757', future_grant=False)
path.write_text(json.dumps(current, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k != 'fixture_binaries'}))
