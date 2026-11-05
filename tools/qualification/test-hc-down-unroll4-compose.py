# SPDX-License-Identifier: MIT
"""Check the complete reversible body and reject missing/ambiguous anchors."""
import importlib.util
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('unroll4', H / 'hc-down-unroll4-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
source = (H.parents[1] / 'kernels/hip/qwen_flash/hc_down_f16_body.inc').read_text()
candidate = m.compose(source)
assert candidate.replace(m.NEW, m.OLD) == source
assert candidate.count(m.NEW) == 1 and m.OLD not in candidate
refused = 0
for bad in (source.replace(m.OLD, ''), source + '\n' + m.OLD,
            candidate, source.replace('kk += 16', 'kk += 32'),
            source.replace('#pragma unroll 2', '#pragma unroll 8')):
    try:
        m.compose(bad)
    except ValueError:
        refused += 1
    else:
        raise AssertionError('Invalid source accepted')
assert refused == 5
# Enumerate the compiler-hint grouping independently of the unchanged body.
native = [(stage * 256 + kk, (kk // 16) % 2)
          for stage in range(40) for group in range(0, 16, 2)
          for kk in range(group * 16, (group + 2) * 16, 16)]
private = [(stage * 256 + kk, (kk // 16) % 2)
           for stage in range(40) for group in range(0, 16, 4)
           for kk in range(group * 16, (group + 4) * 16, 16)]
assert native == private and len(native) == 640
assert [x[0] for x in native] == list(range(0, 10240, 16))
assert sum(x[1] == 0 for x in native) == sum(x[1] == 1 for x in native) == 320
print('{"passed":true,"GPU_used":false,"reversible_source_edits":1,'
      '"invalid_sources_refused":5,"same_ordered_K16_updates":640}')
