# SPDX-License-Identifier: MIT
"""Fresh installed-PyTorch private CUDA RNG oracle; no model or production changes."""
from pathlib import Path
import argparse
import ctypes as c
import hashlib
import json
import struct
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('original-root','library','output','frozen-fixtures'):p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
sys.path.insert(0,str(a.original_root/'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.families.qwen4_exp.cuda import qmm
class Span(c.Structure):_fields_=[('data',c.c_void_p),('bytes',c.c_uint64)]
class Args(c.Structure):
    _fields_=[(name,c.c_uint32) for name in ('abi_version','struct_bytes','kind','multiprocessors','max_threads_per_multiprocessor')]+[
        (name,c.c_uint64) for name in ('count','seed','offset')]+[('stream',c.c_void_p),('output',Span)]
class Plan(c.Structure):
    _fields_=[('blocks',c.c_uint32),('unroll',c.c_uint32)]+[(name,c.c_uint64) for name in ('output_bytes','counter_increment','next_offset')]
class Pack(c.Structure):_fields_=[('abi_version',c.c_uint32),('struct_bytes',c.c_uint32),('stream',c.c_void_p),('buffers',Span*9)]
class Error(c.Structure):_fields_=[('message',c.c_char*256)]
lib=c.CDLL(str(a.library));rng=lib.lie_cuda_hc_check_rng_enqueue;rng.argtypes=[c.POINTER(Args),c.POINTER(Error)];rng.restype=c.c_int
layout=lib.lie_cuda_hc_check_rng_layout;layout.argtypes=[c.POINTER(Args),c.POINTER(Plan),c.POINTER(Error)];layout.restype=c.c_int
pack=lib.lie_cuda_hc_check_pack_enqueue;pack.argtypes=[c.POINTER(Pack),c.POINTER(Error)];pack.restype=c.c_int
runtime=c.CDLL('/usr/local/cuda/lib64/libcudart.so');runtime.cudaDeviceGetAttribute.argtypes=[c.POINTER(c.c_int),c.c_int,c.c_int]
def attr(key):
 v=c.c_int();code=runtime.cudaDeviceGetAttribute(c.byref(v),key,0)
 if code:raise RuntimeError('CUDA attribute query failed')
 return v.value
sms,threads=attr(16),attr(39)
if sms!=torch.cuda.get_device_properties(0).multi_processor_count:raise RuntimeError('CUDA geometry differs')
stream=torch.cuda.Stream();device=torch.device('cuda',0)
record={'scope':'Private CUDA RNG and byte-layout qualification only; no model forward or fusion selection',
        'torch_version':torch.__version__,'multiprocessors':sms,'max_threads_per_multiprocessor':threads,
        'library_sha256':hashlib.sha256(a.library.read_bytes()).hexdigest(),'cases':[],'packing':[],
        'frozen_fields':[],'fixture_manifest':{},'errors':[],'exit_code':125}
offsets=[]
def save():(a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
def raw(t):return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
def witness(name,data):
 (a.output/name).write_bytes(data);record['fixture_manifest'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
def span(t):return Span(t.data_ptr(),t.numel()*t.element_size())
def field(name,left,right):
 l,r=raw(left),raw(right);row={'name':name,'bytes':len(l),'original_sha256':hashlib.sha256(l).hexdigest(),
                            'native_sha256':hashlib.sha256(r).hexdigest(),'exact':l==r}
 witness(name+'-original.bin',l);witness(name+'-native.bin',r)
 if l!=r:row['first_byte_mismatch']=next(i for i,(x,y) in enumerate(zip(l,r)) if x!=y)
 return row
def draw(name,kind,count,generator,seed,offset):
 before=generator.get_offset()
 if kind==0:left=torch.randint(-(2**31),2**31-1,(count,),generator=generator,device=device,dtype=torch.int64).to(torch.int32)
 else:
  left=torch.randn((count,),generator=generator,device=device,dtype=torch.float32)
  if kind==3:left=left.abs()*.02+.001
  if kind==4:left=left*.02
  if kind!=1:left=left.to(torch.bfloat16)
 after=generator.get_offset();right=torch.empty_like(left)
 args=Args(1,c.sizeof(Args),kind,sms,threads,count,seed,offset,stream.cuda_stream,span(right));plan=Plan();error=Error()
 if layout(c.byref(args),c.byref(plan),c.byref(error)) or rng(c.byref(args),c.byref(error)):raise RuntimeError(error.message.decode())
 stream.synchronize();row=field(name,left,right)
 row.update(kind=kind,count=count,seed=seed,original_offset_before=before,original_offset_after=after,
            native_offset_before=offset,native_offset_after=plan.next_offset,blocks=plan.blocks,unroll=plan.unroll)
 row['counter_exact']=before==offset and after==plan.next_offset
 record['cases'].append(row);offsets.extend((before,after));save()
 return left,right,plan.next_offset
try:
 with torch.no_grad(),torch.cuda.stream(stream):
  gen=torch.Generator(device=device).manual_seed(2639);offset=0;upmix=[]
  for i,(kind,count) in enumerate(((0,409600),(3,102400),(4,102400),(2,5440),(2,174080),(2,10240),(2,327680))):
   left,right,offset=draw('upmix-'+str(i),kind,count,gen,2639,offset);upmix.append((left,right))
  inputs=[pair[1] for pair in upmix[:3]]
  tiled=qmm.make_q4(upmix[0][0].reshape(10240,40),upmix[1][0].reshape(10240,10),upmix[2][0].reshape(10240,10),'tiled')
  frag=qmm.make_q4(upmix[0][0].reshape(10240,40),upmix[1][0].reshape(10240,10),upmix[2][0].reshape(10240,10),'frag')
  native=[torch.empty_like(t) for t in (tiled.weight,tiled.scales,tiled.biases,frag.weight,frag.scales,frag.biases)]
  args=Pack(1,c.sizeof(Pack),stream.cuda_stream)
  for i,t in enumerate(inputs+native):args.buffers[i]=span(t)
  error=Error()
  if pack(c.byref(args),c.byref(error)):raise RuntimeError(error.message.decode())
  stream.synchronize()
  for i,(old,new) in enumerate(zip((tiled.weight,tiled.scales,tiled.biases,frag.weight,frag.scales,frag.biases),native)):
   record['packing'].append(field('pack-'+str(i),old,new))
  # Bind the fresh oracle to both actual unchanged-original self-check fixtures.
  for rows,act_at,norm_at in ((17,3,4),(32,5,6)):
   fields=(upmix[act_at][0],tiled.weight,tiled.scales,tiled.biases,upmix[norm_at][0])
   for label,t in zip(('act','tiled-words','scales','biases','normed'),fields):
    path=a.frozen_fixtures/('rows-'+str(rows)+'-'+label+'.bin');data=raw(t);frozen=path.read_bytes()
    record['frozen_fields'].append({'name':path.name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'exact':data==frozen})
  gen=torch.Generator(device=device).manual_seed(1927);offset=0
  for i,(kind,count) in enumerate(((2,71680),(1,10240),(2,28),(2,17920),(1,53760),(2,161280),(1,63))):
   _,_,offset=draw('write-norm-'+str(i),kind,count,gen,1927,offset)
  # Exercise tails, launch-grid bounds and each native distribution.
  limit=sms*(threads//256)*256*4
  counts=(1,255,256,257,1023,1024,1025,limit-1,limit,limit+1)
  gen=torch.Generator(device=device).manual_seed(0);offset=0
  for kind in range(5):
   for i,count in enumerate(counts):_,_,offset=draw('boundary-'+str(kind)+'-'+str(i),kind,count,gen,0,offset)
  witness('original-offsets.bin',struct.pack('<'+'Q'*len(offsets),*offsets))
  record.update(cases_count=len(record['cases']),packing_count=len(record['packing']),frozen_fields_count=len(record['frozen_fields']))
  record['all_fields_exact']=all(x['exact'] and x['counter_exact'] for x in record['cases']) and all(x['exact'] for x in record['packing']+record['frozen_fields'])
  if not record['all_fields_exact'] or (record['cases_count'],record['packing_count'],record['frozen_fields_count'])!=(64,6,10):raise RuntimeError('Strict private RNG/layout parity failed')
  record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:save()
print(json.dumps({k:v for k,v in record.items() if k not in ('cases','packing','frozen_fields','fixture_manifest')}),flush=True)
raise SystemExit(record['exit_code'])
