# SPDX-License-Identifier: MIT
"""Bound only the four-vector SSM epilogue loop; preserve the selected K loop.

The source is composed from the canonical numerical owner. This is a private
experiment, not a product dispatch or a second implementation of its math.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ssm_isolation', Q / 'ssm-cu-mode-compose.py')
isolation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isolation)

BEFORE = '''#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  const unsigned row = r0 + row_l + v * 4;'''
AFTER = '''#pragma unroll 1
                for (int v = 0; v < 4; ++v) {
                  const unsigned row = r0 + row_l + v * 4;'''
RENAMES = (
    ('ssm-cu-mode', 'ssm-epilogue-vector'),
    ('DenseF16SsmCuModeKernel', 'DenseF16SsmEpilogueVectorKernel'),
    ('SsmCuModeBoundaryKernel', 'SsmEpilogueVectorBoundaryKernel'),
    ('lie_qualify_ssm_cu_mode', 'lie_qualify_ssm_epilogue_vector'),
)


def change_body(raw):
    text = raw.decode()
    if text.count(BEFORE) != 1 or AFTER in text:
        raise ValueError('Selected SSM vector epilogue anchor changed')
    changed = text.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != text:
        raise ValueError('SSM epilogue reverse projection differs')
    # Compare both sides of the exact anchor, not an indentation-wide replace:
    # unrelated earlier pragmas have the same indentation in the canonical body.
    if changed.split(AFTER,1) != text.split(BEFORE,1):
        raise ValueError('SSM computation preceding epilogue changed')
    return changed.encode()


def compose(*inputs, sentinel=False):
    original, inherited = isolation.compose(*inputs)
    files = {}
    for name, raw in original.items():
        text = raw.decode()
        new_name = name
        for before, after in RENAMES:
            text = text.replace(before, after)
            new_name = new_name.replace(before, after)
        if name == 'ssm-cu-mode-body.inc' and not sentinel:
            text = change_body(text.encode()).decode()
        files[new_name] = text.encode()
    return files, dict(
        passed=True, sentinel=sentinel,
        source_axis='SSM epilogue float4 loop: full unroll to bounded four iterations',
        reversible_pragma_edits=0 if sentinel else 1,
        numerical_statements_exact=True, K_loop_and_prefetch_exact=True,
        accumulator_indexing_exact=True, barriers_and_LDS_ownership_exact=True,
        weights_inputs_precision_and_rounding_exact=True,
        complete_projection_and_boundary_entry_preserved=True,
        geometry=dict(BM=256, BN=128, BK=2, WM=8, WN=1, grid=[16,64,1], threads=256),
        numerical_GPU_qualified=False, HIP_compiled=False, performance_measured=False,
        normal_default_changed=False, parent_composition=inherited,
        generated_sha256={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--sentinel', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    files, proof = compose(*isolation.inputs(), sentinel=a.sentinel)
    for name, raw in files.items():
        (a.output / name).write_bytes(raw)
    (a.output / 'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True, sentinel=a.sentinel, HIP_compiled=False, GPU_tested=False)))
