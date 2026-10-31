# SPDX-License-Identifier: MIT
"""Bounded GGUF metadata-only HC source census; never reads tensor payloads."""
import hashlib,json,os,re,struct,sys
from pathlib import Path
LIMIT=64*1024*1024
BYTES=6553600

def identity(s):return dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
def inspect(path,expected_stat):
 fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
 with os.fdopen(fd,'rb')as f:
  before=identity(os.fstat(f.fileno()));assert before==expected_stat
  def read(n):
   assert type(n)is int and 0<=n<=LIMIT and f.tell()+n<=LIMIT
   raw=f.read(n);assert len(raw)==n;return raw
  def integer(code):return struct.unpack('<'+code,read(struct.calcsize('<'+code)))[0]
  def text():
   n=integer('Q');assert n<=1048576;return read(n).decode('utf8')
  def skip(n):
   assert type(n)is int and 0<=n<=LIMIT and f.tell()+n<=LIMIT
   f.seek(n,1)
  def value(kind,level=0):
   sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
   assert level<5
   if kind in sizes:skip(sizes[kind])
   elif kind==8:n=integer('Q');skip(n)
   elif kind==9:
    item=integer('I');count=integer('Q');assert count<=1000000
    if item in sizes:skip(count*sizes[item])
    else:
     for _ in range(count):value(item,level+1)
   else:raise AssertionError('Unknown GGUF metadata type')
  assert read(4)==b'GGUF' and integer('I')==3
  nt,nk=integer('Q'),integer('Q');assert 0<nt<=100000 and 0<nk<=100000
  alignment=32
  for _ in range(nk):
   key=text();kind=integer('I')
   if key=='general.alignment':assert kind==4;alignment=integer('I')
   else:value(kind)
  assert 0<alignment<=4096 and not alignment&(alignment-1)
  found=[];excluded=[];names=set()
  for _ in range(nt):
   name=text();assert name not in names;names.add(name)
   nd=integer('I');assert 1<=nd<=4
   dims=[integer('Q')for _ in range(nd)];kind,offset=integer('I'),integer('Q')
   match=re.fullmatch(r'blk\.(\d+)\.hc_(attn|ffn)_up\.weight',name)
   if not match:continue
   layer=int(match[1])
   if layer>=48:excluded.append(name);continue
   assert kind==1 and dims[:2]==[320,10240] and all(v==1 for v in dims[2:])
   found.append(dict(name=name,layer=layer,operation=match[2],GGUF_type=kind,dimensions=dims,
    source_bytes=BYTES,mirror_bytes=BYTES,relative_offset=offset))
  header_end=f.tell();data_offset=(header_end+alignment-1)//alignment*alignment
  assert len(found)==96 and {(x['layer'],x['operation'])for x in found}=={(i,k)for i in range(48)for k in ('attn','ffn')}
  previous=0
  for row in sorted(found,key=lambda x:x['relative_offset']):
   start=data_offset+row['relative_offset'];assert start>=data_offset and start>=previous
   assert start+BYTES<=before['bytes'];previous=start+BYTES;row['source_file_offset']=start
  assert identity(os.fstat(f.fileno()))==before
 table=sorted(found,key=lambda r:(r['layer'],r['operation']))
 raw=json.dumps(table,sort_keys=True,separators=(',',':')).encode()
 return dict(passed=True,metadata_only=True,GPU_used=False,tensor_payload_read=False,
  source_stat=before,metadata_header_end=header_end,data_offset=data_offset,
  actual_source_slots=len(table),original_type='F16',original_bytes=96*BYTES,mirror_bytes=96*BYTES,
  tensor_metadata_sha256=hashlib.sha256(raw).hexdigest(),tensors=table,excluded_other_layer_HC=excluded)
if __name__=='__main__':
 r=Path(sys.argv[1]);p=json.loads((r/'plan.json').read_text())
 out=inspect(p['model_path'],p['model_assets']['qwen']['stat'])
 (r/(sys.argv[2]+'-hc-inventory.json')).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items()if k!='tensors'}))
