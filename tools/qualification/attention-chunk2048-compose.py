# SPDX-License-Identifier: MIT
"""Reversible parameter specialization of the exact selected attention body."""
import hashlib
import json
from pathlib import Path
import sys

PARENT_SHA256 = 'c3bae420e92678a22b568549f3e45887040ffd0566cbbaff9512a40ab5c72384'


def compose(source):
    assert hashlib.sha256(source).hexdigest() == PARENT_SHA256, 'Selected attention source changed'
    text = source.decode()
    edits = [
        ('WmmaCausalAttentionKernel(', 'WmmaTaggedChunk2048Kernel('),
        ('float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,\n'
         '    std::uint32_t first_query_group = 0) {',
         'float* __restrict__ out, std::uint32_t start_pos, std::uint32_t,\n'
         '    std::uint32_t = 0) {\n'
         '  constexpr std::uint32_t n_tokens = 2048;\n'
         '  constexpr std::uint32_t first_query_group = 0;\n'
         '  static_assert(kPackHeads && kQueryRows == 4 && kKeys == 16 &&\n'
         '                kMaskCapacity == kWmmaMaxMaskWords);'),
    ]
    generated = text
    for before, after in edits:
        assert generated.count(before) == 1
        generated = generated.replace(before, after, 1)
    restored = generated
    for before, after in reversed(edits):
        assert restored.count(after) == 1
        restored = restored.replace(after, before, 1)
    assert restored == text
    return generated, edits


if __name__ == '__main__':
    source, destination = map(Path, sys.argv[1:])
    body, edits = compose(source.read_bytes())
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'attention-chunk2048-body.hpp').write_text(body)
    (destination / 'composition.json').write_text(json.dumps(dict(
        passed=True, parent_sha256=PARENT_SHA256, source_reversible=True,
        edits=[dict(before=a, after=b) for a,b in edits],
        arithmetic_and_masks_unchanged=True, GPU_used=False,
        numerical_or_performance_qualification=False), indent=2) + '\n')
