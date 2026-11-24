# SPDX-License-Identifier: MIT
"""Compose one private HC load path and reuse the actual entry/graph CPU tests."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[2]
T = R / 'tools/qualification'
B = Path(sys.argv[1]).resolve()
B.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location('hc_next_weights', T / 'hc-next-weights-compose.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
body, proof = m.compose((R / 'kernels/hip/qwen_flash/hc_moe_half_body.inc').read_bytes())
(B / 'hc-next-weights-body.inc').write_bytes(body)
names = [('lie_qualify_hc_moe_wave_scale', 'lie_qualify_hc_moe_next_weights'),
         ('HcMoeHalfWaveScaleKernel', 'HcMoeNextWeightsBufferKernel'),
         ('HcMoeHalfRegisterEvenKernel', 'HcMoeHalfIssueFenceKernel')]
entry = (T / 'hc-moe-wave-scale-entry.inc').read_text()
for old, new in names:
    assert old in entry
    entry = entry.replace(old, new)
(B / 'actual-next-weights-entry.inc').write_text(entry)
graph = (T / 'hc-moe-wave-scale-graph.inc').read_text()
for old, new in names:
    graph = graph.replace(old, new)
(B / 'hc-moe-wave-scale-graph.inc').write_text(graph)
for kind in ('entry', 'graph'):
    original = (R / f'tests/test_hc_moe_wave_scale_{kind}.cpp').read_text()
    test = original.replace('"../tools/qualification/hc-moe-wave-scale-probe.h"', '"hc-next-weights-probe.h"')
    test = test.replace('"../tools/qualification/hc-moe-wave-scale-entry.inc"', '"actual-next-weights-entry.inc"')
    test = test.replace('"../tools/qualification/hc-moe-wave-scale-graph.inc"', '"hc-moe-wave-scale-graph.inc"')
    for old, new in names:
        test = test.replace(old, new)
    (B / f'actual-next-weights-{kind}.cpp').write_text(test)
    reverse = test
    for old, new in reversed(names):
        reverse = reverse.replace(new, old)
    reverse = reverse.replace('"hc-next-weights-probe.h"', '"../tools/qualification/hc-moe-wave-scale-probe.h"')
    reverse = reverse.replace('"actual-next-weights-entry.inc"', '"../tools/qualification/hc-moe-wave-scale-entry.inc"')
    reverse = reverse.replace('"hc-moe-wave-scale-graph.inc"', '"../tools/qualification/hc-moe-wave-scale-graph.inc"')
    assert reverse == original
proof.update(actual_16_argument_entry_reused=True, borrowed_span_owner='lie_qwen_hc_moe_next_plan',
    original_CPU_entry_and_graph_tests_reused_verbatim_except_identifiers=True,
    source_sha256={str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (T / 'hc-next-weights-probe.hip', T / 'hc-next-weights-buffer.hpp',
                  T / 'hc-next-weights-address.h', T / 'hc-moe-wave-scale-entry.inc',
                  R / 'include/lie/qwen_hc_moe_next.h')})
(B / 'source-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
print(json.dumps(proof))
