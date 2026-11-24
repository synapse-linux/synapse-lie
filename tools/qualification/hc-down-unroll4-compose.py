# SPDX-License-Identifier: MIT
"""Change only the canonical HC-down K16 loop's compiler unroll hint."""
import hashlib
import json
from pathlib import Path
import sys

OLD = '#pragma unroll 2\n    for (int kk = 0; kk < BK; kk += 16) {'
NEW = '#pragma unroll 4\n    for (int kk = 0; kk < BK; kk += 16) {'


def compose(source):
    if source.count(OLD) != 1 or NEW in source:
        raise ValueError('Expected one original HC-down K16 unroll anchor')
    result = source.replace(OLD, NEW)
    if result.count(NEW) != 1 or result.replace(NEW, OLD) != source:
        raise ValueError('HC-down composition must reverse exactly')
    return result


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    original = source.read_text()
    result = compose(original)
    output.write_text(result)
    output.with_suffix('.composition.json').write_text(json.dumps(dict(
        schema='lie.hc-down-unroll4-composition.v1', passed=True,
        source_sha256=hashlib.sha256(original.encode()).hexdigest(),
        output_sha256=hashlib.sha256(result.encode()).hexdigest(),
        edits=1, original_unroll=2, candidate_unroll=4,
        arithmetic_memory_barriers_and_ownership_source_unchanged=True,
        GPU_compiled=False, GPU_used=False), indent=2) + '\n')
