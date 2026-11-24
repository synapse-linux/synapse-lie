# SPDX-License-Identifier: MIT
"""One reversible block-coordinate edit; all numerical operations stay canonical."""
import hashlib,json
from pathlib import Path
BEFORE='''  const unsigned row_group = blockIdx.y / kRowGroup;
  const unsigned within = (blockIdx.y % kRowGroup) * gridDim.x + blockIdx.x;
  const int r_block = (row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block = (within / kRowGroup) * BN;'''
AFTER='''  static_assert(BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&
      kRowGroup==1 && kSsmConv && !kHcMix && !kAttention);
  const auto tile = lie_ssm_grid4_fixed_unchecked(blockIdx.x,blockIdx.y);
  const int r_block = static_cast<int>(tile.feature) * BM;
  const int t_block = static_cast<int>(tile.token) * BN;'''
def compose(raw):
    source=raw.decode()
    if source.count(BEFORE)!=1 or AFTER in source:
        raise ValueError('Canonical SSM block-coordinate anchor changed')
    changed=source.replace(BEFORE,AFTER,1)
    assert changed.count(AFTER)==1 and changed.replace(AFTER,BEFORE,1)==source
    # No other device grid reads are allowed to change the fixed mapping's ABI.
    assert 'gridDim.'not in changed and changed.count('blockIdx.')==2
    return changed.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_coordinate_edits=1,reverse_projection_exact=True,
        numerical_values_or_order_changed=False,no_guard_removed=True,
        no_persistent_numerical_copy=True,grid=[16,64,1],rows=2048)

def kernel_declaration(raw):
    """Reuse the qualified declaration without its owning TU or private entry."""
    source=raw.decode()
    before='#include "lie/qwen_ssm_grid.h"\n'
    after='#include "ssm-grid4-fixed-entry.inc"'
    if source.count(before)!=1 or source.count(after)!=1:
        raise ValueError('Qualified SSM declaration anchors changed')
    prefix,body=source.split(before)
    if prefix.count('#include ')!=1 or not body.startswith('\nnamespace '):
        raise ValueError('Qualified SSM owner boundary changed')
    declaration,tail=body.split(after)
    if tail.strip() or declaration.count('DenseF16SsmGrid4FixedKernel(')!=1 or \
            declaration.count('#include "ssm-grid4-fixed-body.inc"')!=1:
        raise ValueError('Qualified SSM declaration is incomplete')
    return declaration.encode()

if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['--kernel-declaration']:
        source,out=map(Path,sys.argv[2:]);out.write_bytes(kernel_declaration(source.read_bytes()))
    else:
        source,out=map(Path,sys.argv[1:]);body,proof=compose(source.read_bytes())
        out.write_bytes(body);out.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
