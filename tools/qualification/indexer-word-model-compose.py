# SPDX-License-Identifier: MIT
"""Compose the shared private model caller, preserving the complete inverse."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def recipe(root):
    return json.loads((root/'adapters/gufo-state/qwen-indexer-word-candidate-edits.json').read_bytes())


def compose(root, raw):
    contract = recipe(root)
    if contract['source_pin'] != 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e':
        raise ValueError('Indexer model source provenance differs')
    text = raw.decode()
    edits = contract['edits']
    for edit in edits:
        if (edit['path'] != 'src/models/qwen38_flash_next/kernels/rocm/executor.cpp' or
                text.count(edit['old']) != 1 or edit['new'] in text):
            raise ValueError('Original selected model caller missing or ambiguous')
        text = text.replace(edit['old'], edit['new'], 1)
    inverse = text
    for edit in reversed(edits):
        if inverse.count(edit['new']) != 1:
            raise ValueError('Private model inverse ambiguous')
        inverse = inverse.replace(edit['new'], edit['old'], 1)
    if inverse.encode() != raw:
        raise ValueError('Private model inverse changed unrelated executor bytes')
    result = text.encode()
    return result, dict(passed=True, parent_sha256=sha(raw), composed_sha256=sha(result),
        recipe_sha256=sha((root/'adapters/gufo-state/qwen-indexer-word-candidate-edits.json').read_bytes()),
        edits=len(edits), inverse_exact=True, shared_bench_server_caller=True,
        session_ABI_changed=False, numerical_bodies_changed=False,
        HIP_compiled=False, model_compiled=False, GPU_used=False,
        normal_default_changed=False, performance_assessed=False)


def probe(root, raw):
    """Extract the actual composed helper/caller; do not reimplement its gate."""
    source = raw.decode()
    old = json.loads((root/'adapters/gufo-state/qwen-indexer-pair-candidate-edits.json').read_bytes())
    helper = next(e['new'].removesuffix(e['old']) for e in old['edits']
                  if e['old'] == 'bool MatrixRows(std::uint32_t rows) {')
    caller = next(e['new'] for e in old['edits'] if e['old'].startswith('      SelectBlocks('))
    for before, after in (
        ('IndexerPairEnabled', 'IndexerFloatCarryEnabled'),
        ('LIE_QWEN_INDEXER_PAIR_', 'LIE_QWEN_INDEXER_FLOAT_CARRY_'),
        ('LIE_DIAG_INDEXER_QUERY_PAIR', 'LIE_DIAG_INDEXER_FLOAT_CARRY'),
        ('lie_qwen_indexer_pair_select', 'lie_qwen_indexer_float_carry_select'),
        ('lie_hip_qwen_indexer_pair', 'lie_hip_qwen_indexer_float_carry'),
        ('indexer pair binding refused', 'indexer float-carry binding refused'),
    ):
        helper, caller = helper.replace(before, after), caller.replace(before, after)
    new = recipe(root)['edits']
    helper = new[1]['new'].removesuffix(new[1]['old']) + helper
    if caller.count(new[2]['old']) != 1:
        raise ValueError('Original model enqueue boundary changed')
    caller = caller.replace(new[2]['old'], new[2]['new'], 1)
    for fragment in (helper, caller):
        if source.count(fragment) != 1:
            raise ValueError('Actual composed model does not contain the expected shared caller')
    return ('// SPDX-License-Identifier: MIT\n' + helper + '\n' +
        'bool Probe::run([[maybe_unused]] std::uint32_t n_tokens,[[maybe_unused]] std::uint32_t start_pos,\n'
        '    std::uint32_t n,std::uint32_t t0,const std::uint32_t* pos,\n'
        '    [[maybe_unused]] bool ordinary_indexer_prefill,[[maybe_unused]] bool prefill_phase,\n'
        '    [[maybe_unused]] std::string* error_msg) {\n' +
        caller + '\n  return true;\n}\n').encode()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--reuse-exact', action='store_true')
    args = ap.parse_args()
    generated, proof = compose(args.root.resolve(), args.parent.read_bytes())
    payload = {'executor.cpp': generated,
        'caller.inc': probe(args.root.resolve(), generated),
        'composition.json': (json.dumps(proof, indent=2)+'\n').encode()}
    if args.output.exists():
        if (not args.reuse_exact or args.output.is_symlink() or
                {p.name for p in args.output.iterdir()} != set(payload) or
                any((args.output/name).is_symlink() or (args.output/name).read_bytes()!=raw
                    for name, raw in payload.items())):
            raise ValueError('Existing private caller differs; use a fresh build directory')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, raw in payload.items():
            (args.output/name).write_bytes(raw)
    print(json.dumps(proof))
