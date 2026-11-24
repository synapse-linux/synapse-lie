# SPDX-License-Identifier: MIT
"""Sparse synthetic files test metadata refusal; no weight payload or GPU use."""
import importlib.util,json,struct,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('inventory',H/'hc-inventory.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def text(s):raw=s.encode();return struct.pack('<Q',len(raw))+raw
neg=[]
with tempfile.TemporaryDirectory()as tmp:
 for fault in ('valid','type','shape','missing','duplicate','overlap','metadata'):
  path=Path(tmp)/fault
  metadata=text('test.strings')+struct.pack('<IIQ',9,8,2)+text('a')+text('b')
  if fault=='metadata':metadata=text('wrong')+struct.pack('<I',99)
  count=95 if fault=='missing'else 96
  data=b'GGUF'+struct.pack('<IQQ',3,count,1)+metadata
  for i in range(count):
   layer=i//2;op='attn'if i%2==0 else'ffn'
   name=f'blk.{layer}.hc_{op}_up.weight'
   if fault=='duplicate'and i==95:name='blk.0.hc_attn_up.weight'
   dims=[320,10240]if fault!='shape'or i else[321,10240]
   kind=0 if fault=='type'and i==0 else 1
   offset=0 if fault=='overlap'and i==1 else i*m.BYTES
   data+=text(name)+struct.pack('<IQQIQ',2,*dims,kind,offset)
  with path.open('wb')as f:f.write(data);f.truncate(((len(data)+31)//32)*32+96*m.BYTES)
  try:out=m.inspect(str(path),m.identity(path.stat()))
  except AssertionError:assert fault!='valid';neg.append(fault)
  else:assert fault=='valid'and out['actual_source_slots']==96 and out['mirror_bytes']==629145600
assert len(neg)==6
(H/'inventory-tests.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,
 actual_synthetic_metadata_read=True,negative_controls=neg),indent=2)+'\n')
print(json.dumps(dict(passed=True,negative_controls=neg,GPU_used=False)))
