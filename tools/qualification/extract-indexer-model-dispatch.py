# SPDX-License-Identifier: MIT
"""Extract the actual composed caller for CPU control-flow checks, not inference."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source', type=Path, required=True)
p.add_argument('--instance', choices=('pair', 'carry'), required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
root = Path(__file__).resolve().parents[2]
recipe = json.loads((root / 'adapters/gufo-state/qwen-indexer-pair-candidate-edits.json').read_text())
helper = next(e['new'].removesuffix(e['old']) for e in recipe['edits']
              if e['old'] == 'bool MatrixRows(std::uint32_t rows) {')
caller = next(e['new'] for e in recipe['edits'] if e['old'].startswith('      SelectBlocks('))
if args.instance == 'carry':
    for old, new in (
        ('IndexerPairEnabled', 'IndexerFloatCarryEnabled'),
        ('LIE_QWEN_INDEXER_PAIR_', 'LIE_QWEN_INDEXER_FLOAT_CARRY_'),
        ('LIE_DIAG_INDEXER_QUERY_PAIR', 'LIE_DIAG_INDEXER_FLOAT_CARRY'),
        ('lie_qwen_indexer_pair_select', 'lie_qwen_indexer_float_carry_select'),
        ('lie_hip_qwen_indexer_pair', 'lie_hip_qwen_indexer_float_carry'),
        ('indexer pair binding refused', 'indexer float-carry binding refused'),
    ):
        helper, caller = helper.replace(old, new), caller.replace(old, new)
source = args.source.read_text()
for fragment in (helper, caller):
    if source.count(fragment) != 1:
        raise ValueError('Composed source lost or duplicated the selected indexer fragment')
# Copy from the emitted executor, rather than implement a second selector.
helper = source[source.index(helper):source.index(helper) + len(helper)]
caller = source[source.index(caller):source.index(caller) + len(caller)]
args.output.write_text('// SPDX-License-Identifier: MIT\n' + helper + '\n' +
    'bool Probe::run([[maybe_unused]] std::uint32_t n_tokens, [[maybe_unused]] std::uint32_t start_pos,\n'
    '    std::uint32_t n, std::uint32_t t0, const std::uint32_t* pos,\n'
    '    [[maybe_unused]] bool ordinary_indexer_prefill, [[maybe_unused]] bool prefill_phase,\n'
    '    [[maybe_unused]] std::string* error_msg) {\n' +
    caller + '\n  return true;\n}\n')
