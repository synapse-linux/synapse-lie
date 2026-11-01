# SPDX-License-Identifier: MIT
"""CPU-only adversarial saved-evidence checks; synthetic constant Q8 operands."""
import copy,gzip,hashlib,importlib.util,json,os,struct,tempfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('q8_planar_reader',Path(__file__).with_name('review-q8-weight-tile.py'))
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
failures=[]
def reject(label,fn):
 try:fn()
 except (AssertionError,KeyError,ValueError,TypeError):failures.append(label)
 else:raise AssertionError('Defect accepted: '+label)
def make_case(m,code=1,dx=0x3800):
 w=struct.pack('<H32b',0x3800,*([code]*32))*(m*80+32)
 x=struct.pack('<HH32b',dx,0,*([1]*32))*112
 return w,x,mirror(w,m),output(m,w,x)
def mirror(w,m,k=2560):
 blocks=m*(k//32);payload=bytearray([0xa5])*(((blocks+7)//8)*272)
 for b in range(blocks):
  t,j=divmod(b,8);payload[t*272+j*2:t*272+j*2+2]=w[(16+b)*34:(16+b)*34+2]
  payload[t*272+16+j*32:t*272+16+j*32+32]=w[(16+b)*34+2:(16+b)*34+34]
 return bytes([0xa5])*64+payload+bytes([0xa5])*64

def output(m,w,x):
 # Constant-row fixture only; compute independently from the encoded first row.
 terms=[]
 for b in range(80):
  d=struct.unpack_from('<e',w,(16+b)*34)[0];ds=struct.unpack_from('<e',x,(16+b)*36)[0]
  qw=struct.unpack_from('<32b',w,(16+b)*34+2);qx=struct.unpack_from('<32b',x,(16+b)*36+4)
  terms.extend(d*ds*u*v for u,v in zip(qw,qx))
 v=struct.pack('<f',sum(terms));return reader.CANARY*16+v*m+reader.CANARY*(reader.COUNT-16-m)
def record(f,ordinal,m,kind,ref,w=b'',x=b'',pm=b'',a=b''):
 f.write(struct.pack('<8Q',ordinal,m,kind,ref,len(w)//34,len(x)//36,len(pm),len(a)//4));f.write(w);f.write(x);f.write(pm);f.write(a);f.write(a)

def graph_fixture():
 logs=[];symbols={'native':'_Z_test_native','candidate':'_Z_test_planar'}
 for label,m,arm,count in [('changed',16384,None,2)]+[(f'timing-{m}-{a}',m,a,3) for m in (16384,13312) for a in (0,1)]:
  for bank in range(count):
   # Match operands between timing arms; diagnostic arms also share read-only spans.
   base=0x10000000 if arm is None else 0x100000000+(0 if m==16384 else 0x80000000)+bank*0x20000000
   b=dict(graph_bank=label,bank=bank,m=m,k=2560,source=base,mirror=base+0x04000000,input=base+0x08000000,output=base+0x08010000+((bank if arm is None else arm)*0x100000),source_bytes=m*80*34,mirror_bytes=m*80*34,input_bytes=2880,output_bytes=m*4)
   logs.append(b);a=bank if arm is None else arm
   args=[b['mirror'],b['input'],b['output']] if a else [b['source'],b['input'],b['output']]
   logs.append(dict(graph_node=label,bank=bank,arm=a,symbol=symbols['candidate' if a else 'native'],grid=[m,1,1],block=[64,1,1],dynamic_lds=0,arguments=args))
  logs.extend(dict(graph_edge=label,**{'from':i,'to':i+1}) for i in range(count-1))
 return logs,symbols

def main():
 logs,symbols=graph_fixture();g=reader.graph_contract(logs,symbols);assert g['explicit_pointer_arguments']==42
 for index,row in enumerate(logs):
  if 'graph_node' in row:
   for slot in range(len(row['arguments'])):
    bad=copy.deepcopy(logs);bad[index]['arguments'][slot]^=4;reject(f'graph{index} argument{slot}',lambda:reader.graph_contract(bad,symbols))
   for field,value in [('symbol',symbols['native'] if row['arm'] else symbols['candidate']),('grid',[1,1,1]),('block',[32,1,1]),('dynamic_lds',4),('arm',1-row['arm'])]:
    bad=copy.deepcopy(logs);bad[index][field]=value;reject(f'graph{index} {field}',lambda:reader.graph_contract(bad,symbols))
  if 'graph_bank' in row:
   for field in ('source_bytes','mirror_bytes','input_bytes','output_bytes'):
    bad=copy.deepcopy(logs);bad[index][field]+=1;reject(f'bank{index} {field}',lambda:reader.graph_contract(bad,symbols))
   bad=copy.deepcopy(logs);bad[index]['mirror']=bad[index]['source'];reject(f'bank{index} alias',lambda:reader.graph_contract(bad,symbols))
  if 'graph_edge' in row:
   bad=copy.deepcopy(logs);bad[index]['to']=row['from'];reject(f'edge{index}',lambda:reader.graph_contract(bad,symbols))
 reject('missing timed node',lambda:reader.graph_contract(logs[:-2],symbols))
 with tempfile.TemporaryDirectory(prefix='q8-input-reader-',dir=os.environ.get('TMPDIR')) as tmp:
  p=Path(tmp)/'arrays.bin.gz';ordinal=0
  with gzip.open(p,'wb',compresslevel=1) as f:
   f.write(b'LIEQ8T01')
   for m in (1,7,8,9,255,256,257,65536):
    a=bytearray(struct.pack('<H32b',0x3800,*([1]*32))*(m+32))
    for i in range(m):struct.pack_into('<H',a,(16+i)*34,i)
    record(f,ordinal,m,3,0,a,b'',mirror(a,m,32));ordinal+=1
   for m in (16384,13312):
    for pattern in range(5):
     w,x,pm,a=make_case(m)
     record(f,ordinal,m,0,0,w,x,pm,a);ordinal+=1
   w,x,pm,a=make_case(16384)
   for replay in range(3):
    changed=bytearray(x)
    for i in range(112):
     struct.pack_into('<H',changed,i*36,0x3000+replay*32)
     for j in range(32):changed[i*36+4+j]=(changed[i*36+4+j]*3+replay+7)&255
    x=bytes(changed);a=output(16384,w,x);record(f,ordinal,16384,0,0,w,x,pm,a);ordinal+=1
   for m in (16384,13312):
    refs=[]
    for bank in range(3):
     w,x,pm,a=make_case(m,bank+1);refs.append((ordinal,a));record(f,ordinal,m,1,bank,w,x,pm,a);ordinal+=1
    for round in range(14):
     for ref,a in refs:record(f,ordinal,m,2,ref,a=a);ordinal+=1
  assert ordinal==111
  checked=reader.arrays(p);assert checked['passed'] and checked['full_rows_FP64_checked']==286720
  w,x,pm,a=make_case(13312)
  bad=bytearray(pm);bad[64]^=1;reject('packed code',lambda:reader.packing(w,bad,13312))
  bad=bytearray(pm);bad[80]^=1;reject('packed scale',lambda:reader.packing(w,bad,13312))
  bad=bytearray(pm);bad[-1]^=1;reject('pack guard',lambda:reader.packing(w,bad,13312))
  bad=bytearray(a);bad[16*4]^=1;reject('unequal full outputs',lambda:reader.exact(a,bad,13312))
  wrong=reader.CANARY*16+bytes(13312*4)+reader.CANARY*(reader.COUNT-16-13312)
  reader.exact(wrong,wrong,13312)
  reject('equal wrong outputs',lambda:reader.full_rows(w,x,wrong,13312))
  reject('short encoded source',lambda:reader.full_rows(w[:-1],x,a,13312))
  synthetic_archive_bytes=p.stat().st_size
  image=Path(tmp)/'loaded-images';image.mkdir();plan={'loaded_images':{}};report=dict(passed=True,memory_objects_observed=2,targets=[])
  for role,tag in [('parent',b'vector'),('candidate',b'vector')]:
   value=b'\x7fELF'+tag*20
   (image/('expected-'+role+'.hsaco')).write_bytes(value);(image/('loaded-'+role+'-storage.hsaco')).write_bytes(value)
   plan['loaded_images'][role]=dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
   report['targets'].append(dict(name=role,expected_prefix_bytes=len(value),loaded_storage_bytes=len(value)))
  info=image/'loaded-codeobjects.json';info.write_text(json.dumps(report));reader.loaded_check(Path(tmp),plan)
  plan.update(schema='synapse-lie.q8-weight-tile-component.v1',graph_symbols=symbols)
  raw=json.dumps(plan).encode();(Path(tmp)/'plan.json').write_bytes(raw);want=hashlib.sha256(raw).hexdigest()
  timings=[dict(timing_round=i,m=m,warmup=i<2,first=i%2,calls=96,native_ms=10.0,tile_ms=9.5) for m in (16384,13312) for i in range(14)]
  prepares=[(m,p,0) for m in (16384,13312) for p in range(5)]+[(16384,0,0)]+[(m,0,b+23) for m in (16384,13312) for b in range(3)]
  transcript=[dict(packing_case=i+1,blocks=m,scale_bits_exact=True,guards=True) for i,m in enumerate((1,7,8,9,255,256,257,65536))]
  transcript+=[dict(packing_ms=1.0,m=m,pattern=pattern,salt=salt,mirror_bytes=m*80*34) for m,pattern,salt in prepares]
  transcript+=[dict(case=i,m=m,changed_graph=i>=10,fp64_max_abs=0.0) for i,m in enumerate([16384]*5+[13312]*5+[16384]*3)]
  transcript+=logs+timings+[dict(complete=True,cases=13,records=111,graph_replays=3,packing_cases=8,refusals=8,timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)]
  log=Path(tmp)/'fixture.stdout.jsonl'
  def save(rows):log.write_text(''.join(json.dumps(row)+'\n' for row in rows))
  save(transcript);full=reader.check(Path(tmp),want);assert full['passed']
  reject('plan SHA',lambda:reader.check(Path(tmp),'0'*64))
  for field,value in [('complete',False),('records',107),('closed',False),('archive_closed',False),('model_inference',True)]:
   bad=copy.deepcopy(transcript);bad[-1][field]=value;save(bad);reject('summary '+field,lambda:reader.check(Path(tmp),want))
  for field,value in [('warmup',1),('native_ms',0.0),('tile_ms',float('nan')),('warmup',False),('calls',32),('first',1)]:
   bad=copy.deepcopy(transcript);item=next(row for row in bad if 'timing_round' in row);item[field]=value
   reject('timing '+field,lambda:reader.timing_check(bad))
  save(transcript)
  prefix=Path(tmp)/'bad-array.gz'
  header=[0,1,3,0,33,0,400,0]
  for slot,value in [(0,1),(1,0),(2,9),(3,1),(4,34),(5,1),(6,0),(7,1)]:
   bad=header.copy();bad[slot]=value
   with gzip.open(prefix,'wb') as f:f.write(b'LIEQ8T01'+struct.pack('<8Q',*bad))
   reject('archive header'+str(slot),lambda:reader.arrays(prefix))
  with gzip.open(prefix,'wb') as f:f.write(b'LIEQ8T01'+struct.pack('<8Q',*header))
  reject('short archive payload',lambda:reader.arrays(prefix))
  for role in ('parent','candidate'):
   target=image/('loaded-'+role+'-storage.hsaco');original=target.read_bytes();target.write_bytes(original[:-1]+bytes([original[-1]^1]));reject('wrong loaded '+role,lambda:reader.loaded_check(Path(tmp),plan));target.write_bytes(original)
  bad=copy.deepcopy(report);bad['passed']=False;info.write_text(json.dumps(bad));reject('loader failed',lambda:reader.loaded_check(Path(tmp),plan))
 print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,complete_synthetic_archive_records=111,synthetic_compressed_archive_bytes=synthetic_archive_bytes,full_output_pairs=103,full_rows_FP64_checked=286720,graph_contract=g,rejected_faults=len(failures),rejected_labels=failures)))

if __name__=='__main__':main()
