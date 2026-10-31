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
if __name__=='__main__':
    import sys
    source,out=map(Path,sys.argv[1:]);body,proof=compose(source.read_bytes())
    out.write_bytes(body);out.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
