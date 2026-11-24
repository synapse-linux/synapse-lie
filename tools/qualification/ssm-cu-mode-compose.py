# SPDX-License-Identifier: MIT
"""Compose an isolated SSM CU-mode TU from the exact qualified numerical body."""
import hashlib
import importlib.util
import json
from pathlib import Path

Q=Path(__file__).resolve().parent
ROOT=Q.parents[1]
spec=importlib.util.spec_from_file_location('qualified_grid4',Q/'ssm-grid4-fixed-compose.py')
grid=importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)
MARKER='/// Dense F16 WMMA GEMM over Q8_0 or F16 weights:'
KERNEL='DenseF16SsmGrid4FixedKernel'
NEW='DenseF16SsmCuModeKernel'
ENTRY='lie_qualify_ssm_grid4_fixed'
NEW_ENTRY='lie_qualify_ssm_cu_mode'
BOUNDARY='SsmConvBoundaryKernel'
NEW_BOUNDARY='SsmCuModeBoundaryKernel'
sha=lambda raw:hashlib.sha256(raw).hexdigest()


def compose(owner,body,declaration,entry,test):
    text=owner.decode()
    if text.count(MARKER)!=1:
        raise ValueError('Canonical SSM helper boundary changed')
    prefix=text.split(MARKER)[0]
    if prefix.count(BOUNDARY+'(')!=1 or prefix.count('struct AttentionProjectionOutput {')!=1:
        raise ValueError('Canonical SSM helper definitions changed')
    if prefix.count('{')-prefix.count('}')!=2 or 'extern "C"'in prefix:
        raise ValueError('Unexpected numerical owner/export in isolated prefix')
    # Keep every helper instruction in source; rename only the boundary symbol
    # so later graph/image proofs cannot confuse it with the imported native.
    renamed_prefix=prefix.replace(BOUNDARY,NEW_BOUNDARY)
    assert renamed_prefix.replace(NEW_BOUNDARY,BOUNDARY)==prefix
    preamble=renamed_prefix+'\n} // namespace\n} // namespace lie::qwen_hip::f16_projection\n'
    fixed,body_proof=grid.compose(body)
    decl=grid.kernel_declaration(declaration).decode()
    if decl.count(KERNEL+'(')!=1:
        raise ValueError('Qualified SSM declaration changed')
    changed_decl=decl.replace(KERNEL,NEW).replace('ssm-grid4-fixed-body.inc','ssm-cu-mode-body.inc')
    assert changed_decl.replace(NEW,KERNEL).replace('ssm-cu-mode-body.inc','ssm-grid4-fixed-body.inc')==decl
    entry_text=entry.decode()
    if (entry_text.count(ENTRY+'(')!=1 or entry_text.count(KERNEL+'<>')!=1 or
        entry_text.count('hipLaunchKernelGGL(')!=2 or entry_text.count('hipGetLastError()')!=2 or
        entry_text.count(BOUNDARY)!=1 or 'if(!lie_qwen_ssm_lds_layout_plan('not in entry_text):
        raise ValueError('Canonical complete SSM entry changed')
    private_entry=entry_text.replace(ENTRY,NEW_ENTRY).replace(KERNEL,NEW).replace(BOUNDARY,NEW_BOUNDARY)
    assert private_entry.replace(NEW_ENTRY,ENTRY).replace(NEW,KERNEL).replace(NEW_BOUNDARY,BOUNDARY)==entry_text
    test_text=test.decode()
    if test_text.count('#include "ssm-grid4-fixed-entry.inc"')!=1:
        raise ValueError('Actual SSM enqueue recorder changed')
    private_test=test_text.replace(ENTRY,NEW_ENTRY).replace(KERNEL,NEW).replace(BOUNDARY,NEW_BOUNDARY).replace(
        'ssm-grid4-fixed-entry.inc','ssm-cu-mode-entry.inc')
    assert private_test.replace(NEW_ENTRY,ENTRY).replace(NEW,KERNEL).replace(NEW_BOUNDARY,BOUNDARY).replace(
        'ssm-cu-mode-entry.inc','ssm-grid4-fixed-entry.inc')==test_text
    files={'ssm-cu-mode-preamble.inc':preamble.encode(),'ssm-cu-mode-body.inc':fixed,
           'ssm-cu-mode-kernel.inc':changed_decl.encode(),'ssm-cu-mode-entry.inc':private_entry.encode(),
           'test-entry.cpp':private_test.encode()}
    return files,dict(passed=True,numerical_source_values_or_order_changed=False,
        body_proof=body_proof,complete_two_launch_entry_preserved=True,
        original_C17_owner_and_borrowed_arguments_preserved=True,
        mode_scope='Complete SSM projection and convolution-boundary kernels only',
        native_exports_recompiled=False,normal_default_changed=False,
        HIP_compiled=False,GPU_tested=False,performance_measured=False,
        source_sha256={n:sha(v)for n,v in zip(('owner','body','declaration','entry','test'),(owner,body,declaration,entry,test))},
        generated_sha256={n:sha(v)for n,v in files.items()})


def inputs(root=ROOT):
    return ((root/'kernels/hip/qwen_flash/f16_projection.hip').read_bytes(),
            (root/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes(),
            (Q/'ssm-grid4-fixed-probe.hip').read_bytes(),
            (Q/'ssm-grid4-fixed-entry.inc').read_bytes(),
            (Q/'test-ssm-grid4-fixed-entry.cpp').read_bytes())


if __name__=='__main__':
    import sys
    output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
    files,proof=compose(*inputs())
    for name,raw in files.items():(output/name).write_bytes(raw)
    (output/'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(dict(passed=True,CPU_source_composition=True,HIP_compiled=False,GPU_tested=False)))
