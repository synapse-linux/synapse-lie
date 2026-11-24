# SPDX-License-Identifier: MIT
"""One reversible K32 compiler-unroll edit over the current canonical SSM body."""
import hashlib,importlib.util,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('retained_fixed_grid',Path(__file__).with_name('ssm-grid4-fixed-compose.py'))
grid=importlib.util.module_from_spec(spec);spec.loader.exec_module(grid)
BEFORE='#pragma unroll\n    for (int kb = 0; kb < BK; ++kb) {'
AFTER='#pragma unroll 1\n    for (int kb = 0; kb < BK; ++kb) {'
def compose(raw):
    fixed,fixed_proof=grid.compose(raw)
    if fixed.count(BEFORE.encode())!=1 or AFTER.encode()in fixed:raise ValueError('Canonical K32 loop anchor changed')
    body=fixed.replace(BEFORE.encode(),AFTER.encode(),1)
    assert body.replace(AFTER.encode(),BEFORE.encode(),1)==fixed
    return body,dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        current_grid4_body_sha256=hashlib.sha256(fixed).hexdigest(),current_grid4_proof=fixed_proof,
        only_new_change='K32 loop unroll1 instead of full unroll',reverse_projection_exact=True,
        numerical_values_or_K16_order_changed=False,barriers_or_load_ownership_changed=False,
        allocation_or_format_changed=False,persistent_numerical_copy=False)
def host_test(raw):
    changes=[('DenseF16SsmGrid4FixedKernel','DenseF16SsmK32LoopKernel'),
        ('lie_qualify_ssm_grid4_fixed','lie_qualify_ssm_k32_loop'),
        ('ssm-grid4-fixed-entry.inc','ssm-k32-loop-entry.inc')]
    text=raw.decode();old=text
    for a,b in changes:
        if text.count(a)!=1 or b in text:raise ValueError('Host recorder anchor changed:'+a)
        text=text.replace(a,b,1)
    reverse=text
    for a,b in reversed(changes):reverse=reverse.replace(b,a,1)
    assert reverse==old
    return text.encode()
def entry(raw):
    text=raw.decode();old=text
    changes=[('lie_qualify_ssm_grid4_fixed','lie_qualify_ssm_k32_loop'),
        ('DenseF16SsmGrid4FixedKernel','DenseF16SsmK32LoopKernel')]
    for a,b in changes:
        if text.count(a)!=1 or b in text:raise ValueError('Private enqueue anchor changed:'+a)
        text=text.replace(a,b,1)
    reverse=text
    for a,b in reversed(changes):reverse=reverse.replace(b,a,1)
    assert reverse==old
    return text.encode()
def review_test(raw):
    text=raw.decode();old=text
    edits=[('review-ssm-grid4-fixed.py','review-ssm-k32-loop.py'),
        ('DenseF16SsmGrid4FixedKernelILi','DenseF16SsmK32LoopKernelILi'),
        ('DenseF16SsmLdsColourKernel','DenseF16SsmGrid4FixedKernel'),
        ('grid4_fixed','k32_loop'),
        ('HERE = Path(__file__).resolve().parent','HERE = Path('+repr(str(R/'tools/qualification'))+')')]
    for a,b in edits:
        if a not in text or b in text:raise ValueError('Fixed-row reader-control anchor changed:'+a)
        text=text.replace(a,b)
    reverse=text
    for a,b in reversed(edits):reverse=reverse.replace(b,a)
    assert reverse==old
    return text.encode()
def native_declarations(raw):
    text=raw.decode();start='#include "hc-up-panel-probe.h"\n'
    stop='extern "C" const void *lie_qualify_hcp_view_function(unsigned variant) {'
    if text.count(start)!=1 or text.count(stop)!=1:raise ValueError('Current native declaration boundary changed')
    declaration=text.split(start,1)[1].split(stop,1)[0]
    if declaration.count('__global__ void HcQ8NormViewPanelMix(')!=1 or \
       declaration.count('#include "hc-up-panel-view-body.inc"')!=1 or \
       'extern "C"'in declaration:raise ValueError('Incomplete native numerical declaration')
    return declaration.encode()
if __name__=='__main__':
    import sys
    if sys.argv[1:2]in [['--host-test'],['--entry'],['--review-test'],['--native-declarations']]:
        src,dst=map(Path,sys.argv[2:]);operation={'--host-test':host_test,'--entry':entry,'--review-test':review_test,'--native-declarations':native_declarations}[sys.argv[1]]
        dst.write_bytes(operation(src.read_bytes()))
    else:
        src,dst=map(Path,sys.argv[1:]);body,proof=compose(src.read_bytes());dst.write_bytes(body)
        dst.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
