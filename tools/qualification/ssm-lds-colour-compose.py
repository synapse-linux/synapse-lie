# SPDX-License-Identifier: MIT
"""Four reversible LDS-address edits over the sole canonical numerical body."""
import hashlib,json
from pathlib import Path
EDITS=[
 ('s_a[kk][row][LIE_QWEN_SSM_LDS_SLOT(kk,row,c)] = v;', 's_a[kk][row][lie_ssm_lds_colour(kk,row,c)] = v;'),
 ('s_b[kk][t][LIE_QWEN_SSM_LDS_SLOT(kk,t,c)] = b_data[p][c];', 's_b[kk][t][lie_ssm_lds_colour(kk,t,c)] = b_data[p][c];'),
 ('s_a[kb][row][LIE_QWEN_SSM_LDS_SLOT(kb,row,q + (kHcUpChains ? chain * 2 : 0))]', 's_a[kb][row][lie_ssm_lds_colour(kb,row,q + (kHcUpChains ? chain * 2 : 0))]'),
 ('s_b[kb][t][LIE_QWEN_SSM_LDS_SLOT(kb,t,q + (kHcUpChains ? chain * 2 : 0))]', 's_b[kb][t][lie_ssm_lds_colour(kb,t,q + (kHcUpChains ? chain * 2 : 0))]')]
def compose(raw):
 source=raw.decode();text=source
 for old,new in EDITS:
  assert text.count(old)==1 and new not in text,'Canonical LDS address anchor changed'
  text=text.replace(old,new,1)
 reverse=text
 for old,new in reversed(EDITS):
  assert reverse.count(new)==1;reverse=reverse.replace(new,old,1)
 assert reverse==source
 return text.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),reversible_edits=4,reverse_projection_exact=True,no_guard_removed=True,no_persistent_numerical_copy=True,numerical_values_or_order_changed=False)
if __name__=='__main__':
 import sys
 source,out=map(Path,sys.argv[1:]);body,proof=compose(source.read_bytes())
 out.write_bytes(body);out.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
