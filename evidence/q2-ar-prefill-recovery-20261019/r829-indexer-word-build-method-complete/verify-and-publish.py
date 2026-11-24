# SPDX-License-Identifier: MIT
"""Publish only executed CPU method gates; no remote build or numerical claim."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = R/'tools/qualification'
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()


j = read(H/'analysis.json')
assert j['passed'] and all(sha(R/name) == pin for name, pin in j['source_sha256'].items())
thermal = [read(H/name/'result.json') for name in
           ['preparation-thermal', 'build-runner-methods-thermal']]
assert all(t['exit_code'] == t['child_exit_code'] == 0 and t['reason'] is None for t in thermal)
assert all(max(t['peak_c'].values()) < 98 for t in thermal)
assert 'Ran 3 tests' in (H/'build-runner-methods-thermal/command.log').read_text()
assert (H/'build-runner-methods-thermal/command.log').read_text().strip().endswith('OK')
commands = read(H/'commands.json')
assert all(c['actual_exit_code'] == c['expected_exit_code'] for c in commands)
assert sum(c['actual_exit_code'] == 1 for c in commands) == 3
result = dict(passed=True, analysis_sha256=sha(H/'analysis.json'),
    verification_source_sha256=sha(Path(__file__)),
    additional_runner_source_sha256={str(p.relative_to(R)):sha(p) for p in
        [Q/'indexer-word-build.py', Q/'test-indexer-word-build.py']},
    CPU_method_tests=8, metadata_mutations_refused=80,
    protected_descriptor_bits_refused=dict(sentinel=448, candidate=438),
    original_R828_exit1_preserved=True, numerical_source_unchanged=True,
    actual_CTest_executed=False, actual_HIP_compiled=False, GPU_used=False,
    model_inference=False, performance_measured=False, normal_selected='R757',
    peak_CPU_C=max(max(t['peak_c'].values()) for t in thermal), future_grant=False)
(H/'final-checks.json').write_text(json.dumps(result, indent=2)+'\n')
report = f'''<!-- SPDX-License-Identifier: MIT -->
# Indexer word-publication private build method: R828–R829

The next build compiles only a private candidate and an unlinked extraction
sentinel. The retained native control image is imported without recompilation.
The sentinel restores all three publication edits to the exact original mark
body. Its eventual full function bytes, resources and descriptor must match
the native. The candidate must preserve complete argument metadata, LDS,
wave32/WGP mode, numerical descriptor controls, all13static barrier packets,
zero scratch/spills and remove the two static global atomic-OR sites. Register
allocation alone may differ. None of these static rules establishes speed.

## Executed local method checks

Two sentinel tests,three metadata/descriptor tests and three build-receipt
intake tests pass. The ABI controls mutate all80actual fields,including the
initial dash-prefixed fields of all21explicit/implicit arguments and language
version items. Sentinel/candidate descriptor controls reject448/438protected
bit mutations. Build-intake controls reject changed/symlinked source bytes,
unsafe names,wrong source paths/counts,missing target/math/assertion flags,
wrong private roles and missing/duplicate/skipped/failing CTest records.
Synthetic compiler/JUnit fixtures test these readers only;they are not executed
compiler or CTest evidence. The existing R827 real C17/sanitizer runs are reused.

R828 first exits1 because the new metadata mutation test misses dash-prefixed
fields and asserts an invented minimum count70after checking57. That failure,
the original source and actual command output are retained. R829 includes all
fields and verifies the actual80;only that test function changes. The two
successful sentinel methods remain retained. Three new source-reuse controls
retain actual exit1,including changed and unexpected files. Exact reuse keeps
inode/mtime/bytes. Local peak {result['peak_CPU_C']}C remains below98C.

## Remaining checklist

- [x] Selected native image/function/descriptor and complete metadata retained.
- [x] Reversible candidate body and unchanged F32score/rank contract: R826.
- [x] Real C17 validator/source-bound enqueue with normal/sanitizer coverage: R827.
- [x] Native extraction sentinel and discriminating static/build intake methods.
- [ ] Actual masked two-object HIP compile and all seven focused CTests.
- [ ] Actual native/sentinel/candidate full-image,ABI,resource and ISA audit.
- [ ] Complete GPU score/mask/rank/tie/causal/tail arrays and changed-input graphs.
- [ ] Balanced complete score-plus-mark timing across short and long contexts.
- [ ] If positive,actual model caller/plan/loaded-image gate and matched full walk.
- [ ] If all applicable gates pass,normal phase/context-specific delivery.

The CMake project and bounded builder are prepared but have not executed on a
HIP host. No numerical GPU,model or throughput claim exists. R822 remains the
sole current GPU scope;all17frozen inputs are exact. R757 remains selected and
MTP optimization stays paused. A fresh predecessor-bound build window can be
frozen only after R822 release;this CPU method creates no admission or grant.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r828-indexer-word-build-method/`
and`r829-indexer-word-build-method-complete/`. Native input contract and complete
ABI fixture carry actual image/function/metadata digests. The private sentinel
must never be linked into a GPU fixture,benchmark or serving executable.
'''
(D/'INDEXER-WORD-BUILD-METHOD-R829.md').write_text(report)
path = H.parent/'CURRENT.json'
current = read(path)
current['indexer_word_build_method_r829'] = dict(
    passed=True, evidence=str((H/'final-checks.json').relative_to(R)),
    analysis_sha256=sha(H/'analysis.json'), CPU_method_tests=8,
    metadata_mutations_refused=80, actual_HIP_compiled=False,
    actual_CTest_executed=False, numerical_GPU_qualified=False,
    performance_assessed=False, original_R828_exit1_preserved=True,
    private_default_off=True, normal_selected='R757', future_grant=False)
path.write_text(json.dumps(current, indent=2)+'\n')
print(json.dumps(result))
