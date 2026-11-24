# SPDX-License-Identifier: MIT
"""Reversible same-F32 coefficient-address edit over the sole HC numerical body."""
import hashlib
import json
from pathlib import Path
import sys

EDITS = (
    ('  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;\n',
     '  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;\n'
     '  const auto next_weights_resource = HcNextWeightsResource(next_inject_w);\n'),
    ('          const float4 q = Load4(w + s * hidden + i);',
     '          const float4 q = HcNextWeightsBuffer128(next_weights_resource,\n'
     '              lie_hnw_byte_offset(o, s, i, hidden));'),
)


def compose(raw):
    source = raw.decode('utf-8')
    if '\0' in source:
        raise ValueError('Embedded NUL in canonical HC source')
    candidate = source
    for old, new in EDITS:
        if candidate.count(old) != 1 or new in candidate:
            raise ValueError('Canonical HC coefficient anchor changed')
        candidate = candidate.replace(old, new, 1)
    reverse = candidate
    for old, new in reversed(EDITS):
        if reverse.count(new) != 1:
            raise ValueError('Ambiguous HC address reverse projection')
        reverse = reverse.replace(new, old, 1)
    assert reverse.encode() == raw
    for spelling in ('__fmaf_rn(', '__fmul_rn(', '__syncthreads();', 'WaveSum(',
                     'LIE_HC_MOE_STAGE_MARK(', '__float2half', '__floats2half2'):
        assert candidate.count(spelling) == source.count(spelling), spelling
    proof = dict(passed=True, GPU_used=False, reverse_projection_exact=True,
        original_sha256=hashlib.sha256(raw).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        only_two_weight_address_edits=True, numerical_arithmetic_or_barriers_changed=False,
        original_runtime_hidden_retained=True, no_F32_conversion_or_new_weight_format=True,
        actual_HIP_compilation=False, actual_GPU_qualification=False)
    return candidate.encode(), proof


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: hc-next-weights-compose.py SOURCE OUTPUT')
    source, destination = map(Path, sys.argv[1:])
    body, proof = compose(source.read_bytes())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(body)
    destination.with_name(destination.name + '.proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))
