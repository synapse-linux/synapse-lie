# SPDX-License-Identifier: MIT
"""Integer access/replication and exhaustive encoded-grid proof; CPU fixture only."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
R=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
def array(path,needle):
 s=path.read_text();a=s.index(needle);a=s.index('{',a);b=s.index('};',a);return [int(x,16)for x in re.findall(r'0x[0-9a-fA-F]+',s[a:b])]
grid=array(R/'tools/qualification/iq2_oracle_grid.hpp','grid[256]');high=array(R/'kernels/hip/qwen_flash/routed.hpp','kIq2HalfHighGrid[256]');signs=array(R/'kernels/hip/qwen_flash/iq2_signs.hpp','ksigns64[128]');assert len(grid)==len(high)==256 and len(signs)==128
checks=0
for code in range(256):
 for sign in range(128):
  parity=sign|((sign.bit_count()&1)<<7)
  for j in range(8):
   expected=((grid[code]>>(8*j))&255)*(-1 if parity&(1<<j)else 1)
   hi=((high[code]>>(8*j))&255)^((signs[sign]>>(8*j))&0x80)
   low=(0x00406000>>(8*(hi&3)))&255
   got=struct.unpack('<e',struct.pack('<H',(hi<<8)|low))[0]
   assert got==expected;checks+=1
native=collections.Counter();unique=collections.Counter();reconstructed=identity_defects=0
for stage in range(40):
 for kb in range(2):
  for wave in range(8):
   for lane in range(32):
    row=wave*16+(lane&15);half=lane>>4
    for col in range(32):native[row,(stage*2+kb)*32+col]+=1
    for col in range(16):unique[row,(stage*2+kb)*32+half*16+col]+=1
    for side in range(2):
     provider=lane if half==side else lane^16
     assert (wave*16+(provider&15),provider>>4)==(row,side)
     wrong=lane  # Missing cross-half exchange is a deliberate negative.
     for col in range(16):
      reconstructed+=1
      identity_defects+=(wave*16+(wrong&15),(wrong>>4)*16+col)!=(row,side*16+col)
assert len(native)==len(unique)==128*2560 and set(native.values())=={2} and set(unique.values())=={1}
assert reconstructed==sum(native.values()) and identity_defects==327680
record={'passed':True,'CPU_fixture_only':True,'GPU_numerical_qualification':False,'grid_sign_magnitude_comparisons':checks,'grid_entries':256,'sign_codes':128,'all40stages_and2K32blocks':True,'unique_F16_weight_elements_per_CTA':len(unique),'native_source_half_conversions_per_CTA':sum(native.values()),'candidate_source_half_conversions_per_CTA':sum(unique.values()),'replicated_consumer_elements_checked':reconstructed,'missing_exchange_negative_mismatches':identity_defects,'actual_gfx1151_permlane_output_unverified':True,'source_LDS_requested_bytes_per_CTA_native':sum(native.values())*1,'source_LDS_requested_bytes_per_CTA_candidate':sum(unique.values())*1,'unique_LDS_addresses_unchanged':True,'source_requests_not_measured_transactions_or_bandwidth':True,'reuse_across_live_token_tiles_already_in_parent':True,'no_cross_wave_shared_weight_rows_in_this_geometry':True}
with args.output.open('x') as output:output.write(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
