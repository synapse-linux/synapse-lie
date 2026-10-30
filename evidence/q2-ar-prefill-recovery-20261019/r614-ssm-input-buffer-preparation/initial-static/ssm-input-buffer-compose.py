# SPDX-License-Identifier: MIT
"""Generate a private qualification include from the single canonical body."""
import hashlib,json
from pathlib import Path

def compose(raw):
    text=raw.decode()
    marker='  uint4 a_codes[kAPer][2];'
    insertion='''  static_assert(AddressMode==2 && kSsmConv && BM==256 && BN==128 && BK==2 &&
      WM==8 && WN==1 && kBPer==1 && kBlockThreads==256 && !kFullTokenTile &&
      !kWave16 && !kStoredHalf && !kCompactA && !kRegisterA && !kRegisterB);
  const auto input_resource=lie_ssm_input_resource(x,static_cast<uint32_t>(batch));
  std::uint32_t input_row_offset[kBPer];
  bool input_live[kBPer];
#pragma unroll
  for(int p=0;p<kBPer;++p) {
    const unsigned token=t_block+(p*kBlockThreads+tid)/BK;
    input_row_offset[p]=token*LIE_SSM_INPUT_ROW_BYTES;
    input_live[p]=token<batch;
  }
'''
    old='''      if (kFullTokenTile || (b_ptr[p] != nullptr && (kSsmConv || kb < num_kb))) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }'''
    new='''      if (input_live[p]) {
        const std::uint32_t offset=input_row_offset[p]+static_cast<uint32_t>(kb)*64;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = lie_ssm_input_load(input_resource,offset+c*16);
        }'''
    assert text.count(marker)==1 and text.count(old)==1,'Canonical B-load anchor changed'
    candidate=text.replace(marker,insertion+marker,1).replace(old,new,1)
    assert candidate.replace(insertion,'',1).replace(new,old,1)==text
    return candidate.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        edits=['Add typed resource and32bit token offsets','Replace B vector global load only'],
        reverse_projection_exact=True,no_persistent_source_copy=True)

if __name__=='__main__':
    import sys
    source,out=map(Path,sys.argv[1:]);body,proof=compose(source.read_bytes())
    out.write_bytes(body);out.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
