# SPDX-License-Identifier: MIT
"""Compare the independent C/CUDA primitive with the unchanged original GPU self-check."""
from pathlib import Path
import argparse
import ctypes as c
import hashlib
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--original-root',type=Path,required=True)
p.add_argument('--library',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
sys.path.insert(0,str(a.original_root/'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.families.qwen4_exp.cuda import hc_check,hc_upmix,qmm,glue

class Span(c.Structure):
    _fields_=[('data',c.c_void_p),('bytes',c.c_uint64)]
class Args(c.Structure):
    _fields_=[(v,c.c_uint32) for v in ('abi_version','struct_bytes','rows','dims','streams','low','store_up')]+[
        ('stream',c.c_void_p),('buffers',Span*8)]
class Error(c.Structure):
    _fields_=[('message',c.c_char*256)]

lib=c.CDLL(str(a.library))
launch=lib.lie_cuda_hc_prefill_upmix_guard_enqueue
launch.argtypes=[c.POINTER(Args),Span,c.POINTER(Error)];launch.restype=c.c_int
stream=torch.cuda.Stream();device=torch.device('cuda',0)
record={'scope':'Equal-input GPU primitive diagnostic; not a model forward, serving qualification or full-engine performance acceptance',
        'library_sha256':hashlib.sha256(a.library.read_bytes()).hexdigest(),
        'original_selfcheck_seed':2639,'tile':[32,128,8],'num_stages':2,
        'tolerance':0,'production_model_selection':False,'cases':[],'guards':[],
        'fixture_manifest':{},'errors':[],'exit_code':125}

def save():
    (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')

def raw(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

def witness(name,t):
    path=a.output/name;data=raw(t)
    if path.exists() and path.read_bytes()!=data:raise RuntimeError('Fixture witness changed: '+name)
    if not path.exists():path.write_bytes(data)
    record['fixture_manifest'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                                     'dtype':str(t.dtype),'shape':list(t.shape)}

def span(t):
    return Span(t.data_ptr(),t.numel()*t.element_size()) if t is not None else Span(None,0)

def arguments(act,q,normed,mixed,sums,streams,up=None):
    if q.layout!='tiled' or q.gs!=32:raise RuntimeError('Expected original tiled group32 weights')
    b=Args(1,c.sizeof(Args),act.shape[0],q.n//streams,streams,q.k,int(up is not None),stream.cuda_stream)
    for i,t in enumerate((act,q.weight,q.scales,q.biases,normed,up,mixed,sums)):
        if t is not None and (t.device!=device or not t.is_contiguous()):raise RuntimeError('Expected contiguous CUDA operands')
        b.buffers[i]=span(t)
    return b

def native(act,q,normed,mixed,sums,streams,up=None,guard=None):
    if guard is None:guard=torch.zeros(1,dtype=torch.int32,device=device)
    b=arguments(act,q,normed,mixed,sums,streams,up);error=Error()
    status=launch(c.byref(b),span(guard),c.byref(error))
    if status:raise RuntimeError('C enqueue failed: '+str(status)+' '+error.message.decode())
    # Diagnostic completion and borrowed-buffer lifetime; not a production wait.
    stream.synchronize()

def compare(left,right):
    lb,rb=left.view(torch.uint8),right.view(torch.uint8)
    equal=bool(torch.equal(lb,rb));row={'bytes':left.numel()*left.element_size(),'exact':equal}
    ld,rd=raw(left),raw(right)
    row.update(original_sha256=hashlib.sha256(ld).hexdigest(),native_sha256=hashlib.sha256(rd).hexdigest())
    if not equal:
        index=next(i for i,(x,y) in enumerate(zip(ld,rd)) if x!=y)
        row.update(first_byte_mismatch=index,byte_mismatches=sum(x!=y for x,y in zip(ld,rd)))
        if left.dtype==torch.bfloat16:
            element=index//2;lf=left.reshape(-1)[element].item();rf=right.reshape(-1)[element].item()
            row.update(first_original_value=lf,first_native_value=rf)
    return row

def candidate(act,q,normed,mixed,sums,streams,*,up=None):
    old_up=torch.empty((act.shape[0],q.n),dtype=torch.bfloat16,device=device) if up is not None else None
    old_mix,old_sums=torch.empty_like(mixed),torch.empty_like(sums)
    hc_upmix.prefill_upmix(act,q,normed,old_mix,old_sums,streams,up=old_up)
    inputs=(act,q.weight,q.scales,q.biases,normed);before=[t.clone() for t in inputs]
    native(act,q,normed,mixed,sums,streams,up)
    row={'rows':act.shape[0],'dims':q.n//streams,'streams':streams,'low':q.k,'store_up':up is not None,
         'input_bytes_preserved':all(torch.equal(t.view(torch.uint8),b.view(torch.uint8)) for t,b in zip(inputs,before)),
         'fields':{'mixed':compare(old_mix,mixed),'sums':compare(old_sums,sums)}}
    if up is not None:row['fields']['up']=compare(old_up,up)
    row['exact']=row['input_bytes_preserved'] and all(v['exact'] for v in row['fields'].values())
    record['cases'].append(row);save()
    if up is not None:
        # Persist actual computed inputs and both outputs, including failures.
        for name,t in zip(('act','tiled-words','scales','biases','normed'),inputs):
            witness('rows-'+str(act.shape[0])+'-'+name+'.bin',t)
        for name,t,n in (('up',old_up,up),('mixed',old_mix,mixed),('sums',old_sums,sums)):
            witness('rows-'+str(act.shape[0])+'-original-'+name+'.bin',t)
            witness('rows-'+str(act.shape[0])+'-native-'+name+'.bin',n)
    save()

def guards(act,q,normed,streams):
    for value in (1,8,-2147483648):
        guard=torch.tensor([value],dtype=torch.int32,device=device)
        for store_up in (False,True):
            outputs=[torch.empty((act.shape[0],q.n//streams),dtype=torch.bfloat16,device=device),
                     torch.empty((act.shape[0],q.n//streams//32),dtype=torch.float32,device=device)]
            up=torch.empty_like(normed) if store_up else None
            for t in outputs+([up] if store_up else []):t.view(torch.uint8).fill_(0x5a)
            native(act,q,normed,*outputs,streams,up,guard)
            untouched=all(bool(torch.all(t.view(torch.uint8)==0x5a)) for t in outputs+([up] if store_up else []))
            preserved=guard.item()==value
            record['guards'].append({'rows':act.shape[0],'guard':value,'store_up':store_up,
                                     'outputs_untouched':untouched,'guard_preserved':preserved,'passed':untouched and preserved})
    save()

try:
    with torch.no_grad(),torch.cuda.stream(stream):
        record['original_unchanged_selfcheck_passed']=hc_check._check_upmix(hc_upmix.prefill_upmix,device)
        save()
        if not record['original_unchanged_selfcheck_passed']:raise RuntimeError('Unchanged original self-check failed')
        record['native_original_selfcheck_passed']=hc_check._check_upmix(candidate,device);save()
        # Independent private RNG; do not replace or alter the original self-check.
        generator=torch.Generator(device=device).manual_seed(2639)
        def random(shape):return torch.randn(shape,generator=generator,device=device,dtype=torch.float32)
        n,low,streams=10240,320,4
        words=torch.randint(-(2**31),2**31-1,(n,low//8),generator=generator,device=device,dtype=torch.int64).to(torch.int32)
        scales=(random((n,low//32)).abs()*.02+.001).to(torch.bfloat16)
        biases=(random((n,low//32))*.02).to(torch.bfloat16)
        tiled=qmm.make_q4(words,scales,biases,'tiled')
        for rows in (511,512,513,2048):
            act=random((rows,low)).to(torch.bfloat16);normed=random((rows,n)).to(torch.bfloat16)
            mix=torch.empty((rows,n//streams),dtype=torch.bfloat16,device=device)
            sums=torch.empty((rows,n//streams//32),dtype=torch.float32,device=device)
            up=torch.empty_like(normed)
            candidate(act,tiled,normed,mix,sums,streams,up=up)
            candidate(act,tiled,normed,mix,sums,streams)
            guards(act,tiled,normed,streams)
        record['all_fields_exact']=all(row['exact'] for row in record['cases'])
        record['all_guards_passed']=all(row['passed'] for row in record['guards'])
        record['cases_count']=len(record['cases']);record['guards_count']=len(record['guards'])
        if not record['native_original_selfcheck_passed'] or not record['all_fields_exact'] or not record['all_guards_passed']:
            raise RuntimeError('Strict original/native primitive parity failed')
        if record['cases_count']!=12 or record['guards_count']!=24:raise RuntimeError('Primitive coverage differs')
        record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:save()
print(json.dumps({k:v for k,v in record.items() if k not in ('cases','guards','fixture_manifest')}),flush=True)
raise SystemExit(record['exit_code'])
