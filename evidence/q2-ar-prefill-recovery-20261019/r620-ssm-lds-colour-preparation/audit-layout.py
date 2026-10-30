# SPDX-License-Identifier: MIT
"""Own coordinate enumeration against a cited gfx1151 service model;no GPU."""
import ast,collections,ctypes,hashlib,json,subprocess
from pathlib import Path
R=Path.cwd();H=Path(__file__).resolve().parent
raw=(H/'upstream-lds_bank_service.py').read_text();tree=ast.parse(raw)
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='_b128_octet_model')
a=next(x for x in fn.body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='half_wave_masks'for t in x.targets))
read_masks=ast.literal_eval(a.value.body);write_masks=ast.literal_eval(a.value.orelse)
assert read_masks==(0x00f0000f,0x000f00f0,0xf0000f00,0x0f00f000)
assert write_masks==(0xff,0xff00,0xff0000,0xff000000)
ret=next(x for x in fn.body if isinstance(x,ast.Return));keywords={x.arg:x.value for x in ret.value.keywords}
assert ast.literal_eval(keywords['bank_count'])==32 and ast.literal_eval(keywords['packet_byte_count'])==16
assert '"gfx1151"'in raw
# Only first-party integer address code is compiled/loaded. Upstream source is
# parsed for documented model data,never imported or executed.
source=H/'address-bridge.c';source.write_text('/* SPDX-License-Identifier: MIT */\n#include "ssm-lds-colour-layout.h"\nuint32_t address_slot(uint32_t k,uint32_t r,uint32_t w){return lie_ssm_lds_colour(k,r,w);}\n')
exe=H/'address-bridge.so';argv=['cc','-std=c17','-Wall','-Wextra','-Werror','-shared','-fPIC','-I'+str(R/'tools/qualification'),str(source),'-o',str(exe)]
p=subprocess.run(argv,capture_output=True);(H/'address-bridge.stderr').write_bytes(p.stderr);assert p.returncode==0
lib=ctypes.CDLL(str(exe));colour=lib.address_slot;colour.argtypes=[ctypes.c_uint32]*3;colour.restype=ctypes.c_uint32

def service(addresses,masks,read=False):
 assert len(addresses)==32 and all(a%16==0 for a in addresses)
 rounds=0
 for mask in masks:
  banks=collections.defaultdict(list)
  for lane,a in enumerate(addresses):
   if mask&(1<<lane):
    for word in range(a//4,a//4+4):banks[word%32].append(word)
  count=max((len(set(x))if read else len(x))for x in banks.values())
  rounds+=count
 return rounds
profiles=[]
for panel,rows,base in [('A',256,0),('B',128,32768)]:
 for wave in range(8):
  for part in range(2 if panel=='A'else 1):
   for word in range(4):
    addresses=[[],[]]
    for tid in range(wave*32,wave*32+32):
     unit=part*256+tid;k,row=unit%2,unit//2
     assert row<rows
     addresses[0].append(base+(k*rows+row)*64+(word^((row>>1)&3))*16)
     addresses[1].append(base+(k*rows+row)*64+colour(k,row,word)*16)
    before,after=[service(a,write_masks)for a in addresses]
    assert (before,after)==(8,4)
    profiles.append(dict(panel=panel,direction='store',wave=wave,part=part,word=word,native_rounds=before,candidate_rounds=after))
  for k in range(2):
   for tile in range(2 if panel=='A'else 8):
    for word in range(4):
     addresses=[[],[]]
     for lane in range(32):
      row=(wave*32 if panel=='A'else 0)+tile*16+(lane&15);assert row<rows
      addresses[0].append(base+(k*rows+row)*64+(word^((row>>1)&3))*16)
      addresses[1].append(base+(k*rows+row)*64+colour(k,row,word)*16)
     before,after=[service(a,read_masks,True)for a in addresses]
     assert (before,after)==(4,4)
     profiles.append(dict(panel=panel,direction='load',wave=wave,k32=k,tile=tile,word=word,native_rounds=before,candidate_rounds=after))
assert len([x for x in profiles if x['direction']=='store'])==96
assert len([x for x in profiles if x['direction']=='load'])==640
result=dict(passed=True,GPU_used=False,source_model='ROCm/hrx-system tree cc4cce8c3771ad2eca42c4c917f4cf11a82ccc94;gfx1151 wave32 b128',upstream_model_sha256=hashlib.sha256(raw.encode()).hexdigest(),upstream_code_executed=False,own_compiled_helper_sha256=hashlib.sha256((R/'tools/qualification/ssm-lds-colour-layout.h').read_bytes()).hexdigest(),store_profiles=96,load_profiles=640,modelled_store_rounds_per_wave_packet=[8,4],modelled_load_rounds_per_wave_packet=[4,4],actual_hardware_counter_qualification=False,measured_bank_conflict_reduction=False,cycle_or_performance_prediction=False,profiles=profiles)
(H/'bank-model.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k!='profiles'}))
