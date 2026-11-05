# SPDX-License-Identifier: MIT
"""Project the declared normal-call edits over the exact accepted R718 source."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r718-attention-tagged-normal-preparation/remote-build'
name = 'workspace/evidence/q2-ar-prefill-recovery-20261019/r718-attention-tagged-normal-preparation/automatic-executor.cpp'
source = (P / name).read_bytes()
sha = lambda raw: hashlib.sha256(raw).hexdigest()
assert sha(source) == json.loads((P / 'strong-closure.json').read_bytes())['artifact_hashes'][name]
manifest_path = R / 'adapters/gufo-state/qwen-q8-cu-mode-owned-edits.json'
manifest = json.loads(manifest_path.read_bytes())
assert manifest['source_pin'] == 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e'


def project(raw):
    text = raw.decode()
    for edit in manifest['edits']:
        assert edit['path'] == 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
        if text.count(edit['old']) != 1 or edit['new'] in text:
            raise ValueError('Normal Q8 caller source anchor differs')
        text = text.replace(edit['old'], edit['new'])
    reverse = text
    for edit in reversed(manifest['edits']):
        assert reverse.count(edit['new']) == 1
        reverse = reverse.replace(edit['new'], edit['old'])
    assert reverse.encode() == raw
    return text.encode()


new = project(source)
semantics = b'ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase'
assert source.count(semantics) == new.count(semantics) == 2
assert source.count(b'lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode)') == 1
assert new.count(b'lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode)') == 1
assert b'__wrap_' not in new and b'LIE_DIAG_Q8_CU_MODE' not in new
refused = 0
for edit in manifest['edits']:
    for bad in (source.replace(edit['old'].encode(), b'', 1), source + edit['old'].encode()):
        try:
            project(bad)
        except ValueError:
            refused += 1
        else:
            raise AssertionError('Broken or duplicate normal caller source accepted')
(H / 'normal-executor.cpp').write_bytes(new)
result = dict(passed=True, CPU_source_only=True, actual_CMake_recipe_executed=False,
    source_edits=2, refused_source_mutations=refused, reverse_projection_exact=True,
    parent_source_sha256=sha(source), candidate_source_sha256=sha(new),
    manifest_sha256=sha(manifest_path.read_bytes()), ordinary_non_MTP_gates_preserved=2,
    shared_C17_call_explicit=True, distinct_observed_route=True,
    original_numeric_source_unchanged=True, HIP_compiled=False, GPU_tested=False,
    normal_model_gate_passed=False, future_grant=False)
(H / 'source-projection.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
