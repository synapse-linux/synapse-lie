# SPDX-License-Identifier: MIT
"""Compare saved GPU values with separate and compiler-flattened FMA chains."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = H.parent / 'r716-hc-up-subwave-preparation'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


# Re-run the unchanged complete first-record validation before this new CPU
# hypothesis. This does not execute GPU code or reinterpret the failure as pass.
saved = runpy.run_path(str(H / 'diagnose-arrays.py'))
weights, low = saved['weights'], saved['low']
actual = saved['candidate'][2][4:4 + 10240]
lanes = np.arange(16)
values = np.zeros((10240, 16), dtype=np.float32)
for high, steps in [(False, 3), (True, 2)]:
    for step in range(steps):
        for component in range(4):
            indices = step * 128 + lanes * 4 + component + (64 if high else 0)
            values = (weights[:, indices].astype(np.float64) * low[indices].astype(np.float64)
                      + values.astype(np.float64)).astype(np.float32)
for offset in (8, 4, 2, 1):
    values = (values + values[:, lanes ^ offset]).astype(np.float32)
flat = values[:, 0]
matches = int(np.count_nonzero(flat.view('<u4') == actual.view('<u4')))
sys.path.insert(0, str(ROOT / 'tools/qualification'))
from amdgpu_function_isa import count_function, function_extent, _INSTRUCTION
plan = json.loads((H / 'window-plan.json').read_bytes())
run = H / plan['label']
old_image = P / 'private-images/co00.hsaco'
loaded = run / 'numerical/loaded-candidate-storage.hsaco'
audits = {}
for index, kind in [(0, 'normal'), (1, 'witness')]:
    symbol = plan['graph_symbols'][1][index]
    text_path = P / ('candidate-' + kind + '-ISA.txt')
    text = text_path.read_text()
    full = count_function(old_image, symbol, text)
    original = function_extent(old_image, symbol)
    observed = function_extent(loaded, symbol)
    assert observed[1:] == original[1:], 'Saved ISA differs from actual loaded numerical function'
    prefix = text.split('ds_bpermute_b32', 1)[0]
    instructions = Counter(match.group(1) for match in _INSTRUCTION.finditer(prefix))
    assert instructions['v_fma_mix_f32'] == 76 and instructions['v_mul_f32_e32'] == 4
    assert 'add_f32' not in prefix, 'Separate low/high combine unexpectedly present'
    audits[kind] = dict(loaded_function_sha256=hashlib.sha256(observed[2]).hexdigest(),
                       retained_ISA_sha256=sha(text_path), full_function_byte_coverage=full['full_function_byte_coverage'],
                       prefix_FMA=76, prefix_multiply=4, prefix_separate_chain_adds=0,
                       first_reduction='shuffle XOR8 then XOR4/XOR2/XOR1; no separate low/high combine')
assert matches == 10240, 'Flattened-chain hypothesis does not explain every saved gate'
assert saved['out']['declared_order_f32_tree_comparison']['native']['matching_rows'] == 10240
assert saved['out']['declared_order_f32_tree_comparison']['candidate']['differing_rows'] == 6706
result = dict(passed=True, CPU_only=True, GPU_used=False, numerical_comparison_passed=False,
              actual_saved_rows_explained=matches,
              native_matches_original_separate_12_8_tree_all_rows=True,
              candidate_matches_flattened_20_FMA_chain_all_rows=True,
              complete_loaded_function_ISA_verified=audits,
              compiler_options_include_fast_math=True,
              cause='Compiler reassociated the separate twelve- and eight-term chains into one twenty-term chain before the16-lane reduction',
              no_numeric_tolerance_changed=True, normal_default_changed=False,
              next='Preserve separate rounded low/high accumulators across their boundary, then re-audit actual machine code and repeat the full unchanged numerical oracle before timing.',
              source_sha256=sha(Path(__file__)), actual_GPU_arrays_sha256=sha(run / 'numerical/arrays.bin.gz'),
              future_grant=False)
(H / 'compiler-reassociation-checks.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
