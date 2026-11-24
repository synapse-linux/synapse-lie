# SPDX-License-Identifier: MIT
"""One K-stage-depth experiment; retain the selected output tile and source math."""
import hashlib
import importlib.util
import json
from pathlib import Path

Q = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('qualified_ssm_isolation', Q / 'ssm-cu-mode-compose.py')
isolation = importlib.util.module_from_spec(spec); spec.loader.exec_module(isolation)
OLD, NEW = 'DenseF16SsmCuModeKernel', 'DenseF16SsmStage32Kernel'
EDITS = (
    ('AddressMode>=0 && AddressMode<=2 && kSsmConv && BM==256 &&\n'
     '    BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1 && !kHcMix &&',
     'AddressMode>=0 && AddressMode<=2 && kSsmConv && BM==256 &&\n'
     '    BN==128 && BK==1 && WM==8 && WN==1 && kRowGroup==1 && !kHcMix &&'),
    ('BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&\n      kRowGroup==1 && kSsmConv',
     'BM==256 && BN==128 && BK==1 && WM==8 && WN==1 &&\n      kRowGroup==1 && kSsmConv'),
    ('lie_ssm_q8_native_row_offset(', 'lie_ssm_stage32_row_offset('),
    ('lie_ssm_q8_native_stage_offset(', 'lie_ssm_stage32_stage_offset('),
    ('(BN == 128 && BK == 2 &&', '(BN == 128 && BK == 1 &&'),
)
sha = lambda b: hashlib.sha256(b).hexdigest()


def change_body(raw):
    text = raw.decode(); before = text
    for old, new in EDITS:
        if text.count(old) != 1 or new in text:
            raise ValueError('Canonical stage32 anchor changed: ' + old)
        text = text.replace(old, new, 1)
    reverse = text
    for old, new in reversed(EDITS): reverse = reverse.replace(new, old, 1)
    assert reverse == before
    assert text.count('__syncthreads()') == before.count('__syncthreads()')
    assert text.count('Wmma(') == before.count('Wmma(')
    return text.encode()


def compose(*inputs):
    original, inherited = isolation.compose(*inputs)
    files = {}
    renames = (('ssm-cu-mode', 'ssm-stage32'), (OLD, NEW),
        ('lie_qualify_ssm_cu_mode', 'lie_qualify_ssm_stage32'),
        ('SsmCuModeBoundaryKernel', 'SsmStage32BoundaryKernel'))
    for name, raw in original.items():
        text = raw.decode(); new_name = name
        for old, new in renames:
            text = text.replace(old, new); new_name = new_name.replace(old, new)
        if name == 'ssm-cu-mode-body.inc': text = change_body(text.encode()).decode()
        if name == 'ssm-cu-mode-kernel.inc':
            old, new = 'int BK=2,int WM=8', 'int BK=1,int WM=8'
            if text.count(old) != 1 or new in text: raise ValueError('Selected stage-depth declaration changed')
            text = text.replace(old, new, 1)
        files[new_name] = text.encode()
    return files, dict(passed=True, source_axis='K32 blocks per LDS stage:2to1',
        selected_output_tile=[256,128], wave_grid=[8,1], block_threads=256,
        source_K16_order_preserved=True, original_Q8_and_F16_values_preserved=True,
        output_or_convolution_contract_changed=False, logical_global_operand_bytes_changed=False,
        dynamic_barriers_per_CTA=dict(native=80,candidate=160),
        source_LDS_bytes=dict(native=49152,candidate=36864),
        native_exports_recompiled=False, HIP_compiled=False, GPU_tested=False,
        normal_default_changed=False, numerical_mirror=False,
        parent_composition=inherited, generated_sha256={k:sha(v) for k,v in files.items()})


if __name__ == '__main__':
    import sys
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    files, proof = compose(*isolation.inputs())
    for name, raw in files.items(): (out / name).write_bytes(raw)
    (out / 'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True, HIP_compiled=False, GPU_tested=False)))
