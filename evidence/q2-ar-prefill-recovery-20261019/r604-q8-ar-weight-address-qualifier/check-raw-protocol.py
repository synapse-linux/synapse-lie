# SPDX-License-Identifier: MIT
"""CPU-only complete archive protocol oracle; no GPU/model/performance evidence."""
import gzip,hashlib,importlib.util,json,struct,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]
spec=importlib.util.spec_from_file_location('raw_review',R/'tools/qualification/review-q8-ar-weight-raw.py')
raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)
file=H/'CPU-only-raw-archive.bin.gz'
with gzip.open(file,'wb',compresslevel=1)as f:
 f.write(b'LIEQ8A01')
 for case in range(8):
  m=16384 if case<4 else 13312;base=(32,34,38,46)[case%4];n=m*80
  source=bytearray([0xa5])*(n*34+128)
  blocks=np.arange(n,dtype=np.uint32)
  scales=np.ndarray((n,),dtype='<u2',buffer=source,offset=base,strides=(34,));scales[:]=blocks&65535
  codes=np.ndarray((n,8),dtype='<u4',buffer=source,offset=base+2,strides=(34,4))
  salt=np.array([(0x9e3779b9*(j+1))&0xffffffff for j in range(8)],dtype=np.uint32)
  for j in range(8):codes[:,j]=(~blocks if j%2 else blocks)^salt[j]
  # Independent grid/two-wave/lane/local-step construction, not the reader's
  # inverse flat-index formula. All original scale encodings remain raw bits.
  rows=np.arange(1025,dtype=np.uint64);rows[-1]=m-1
  lane=np.arange(32,dtype=np.uint64)[None,None,:,None]
  wave=np.arange(2,dtype=np.uint64)[None,:,None,None]
  step=np.arange(5,dtype=np.uint64)[None,None,None,:]
  global_block=rows[:,None,None,None]*80+lane//4+(wave+2*step)*8
  pair=(2*(lane%4)).astype(np.intp)
  out=np.full((raw.COUNT+32,4),0xcdcdcdcd,dtype='<u4')
  values=out[16:-16]
  values[:,0]=(global_block*34).ravel();values[:,1]=(global_block&65535).ravel()
  values[:,2]=(global_block.astype(np.uint32)^salt[pair]).ravel()
  values[:,3]=((~global_block.astype(np.uint32))^salt[pair+1]).ravel()
  f.write(struct.pack('<8Q',case,m,base,len(source),raw.COUNT,len(out),16,0));f.write(source);f.write(out.tobytes())
result=raw.check(file);assert result['cases']==8 and result['integer_packets']==2624000
# Header/truncation defects fail before any alleged measured record can pass.
negative=[]
for name,data in [('bad-magic',b'badmagic'),('short-header',b'LIEQ8A01'+bytes(7)),
 ('wrong-ordinal',b'LIEQ8A01'+struct.pack('<8Q',1,16384,32,16384*80*34+128,328000,328032,16,0)),
 ('wrong-count',b'LIEQ8A01'+struct.pack('<8Q',0,16384,32,16384*80*34+128,327999,328032,16,0))]:
 p=H/('CPU-only-'+name+'.gz')
 with gzip.open(p,'wb')as f:f.write(data)
 try:raw.check(p)
 except (AssertionError,EOFError,gzip.BadGzipFile):negative.append(name)
 else:raise AssertionError('Accepted '+name)
proof=dict(passed=True,CPU_only=True,GPU_used=False,numerical_equivalence_proven=False,
 full_protocol_result=result,negative_controls=negative,archive_bytes=file.stat().st_size,
 archive_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),source='Independent synthetic CPU grid,not a hardware observation')
(H/'CPU-raw-protocol.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
