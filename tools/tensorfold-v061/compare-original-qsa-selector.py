# SPDX-License-Identifier: MIT
"""Same-device original/native selector control on identical synthetic scores, through 1M."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

p=argparse.ArgumentParser(description=__doc__)
for name in ('source','library','output'):p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.source/'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.families.qwen4_exp.cuda import attention

class Span(ct.Structure):_fields_=[('data',ct.c_void_p),('bytes',ct.c_uint64)]
class Args(ct.Structure):
    _fields_=[(k,ct.c_uint32) for k in ('abi','size','rows','capacity','context','budget','ratio')]+[('stream',ct.c_void_p)]+[(k,Span) for k in ('position','scores','ids','counts','sparse','status')]
class Error(ct.Structure):_fields_=[('message',ct.c_char*256)]
lib=ct.CDLL(str(a.library));call=lib.lie_cuda_qsa_select_enqueue;call.argtypes=[ct.POINTER(Args),ct.POINTER(Error)];call.restype=ct.c_int
assert ct.sizeof(Args)==136
stream=torch.cuda.Stream();controls=[]
def span(t):return Span(t.data_ptr(),t.numel()*t.element_size())
def digest(t):return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
with torch.cuda.stream(stream):
    for context,rows in ((131072,1),(131073,1),(262144,63),(262144,64),(262144,65),(1048576,256)):
        capacity=1048576;nb=(capacity+3)//4;pos=context-rows
        b=torch.arange(nb,device='cuda',dtype=torch.int64)
        for pattern in ('ascending','descending','ties','signed-zeros','repeated'):
            if pattern=='ascending':base=b.float()
            elif pattern=='descending':base=-b.float()
            elif pattern=='ties':base=torch.ones(nb,device='cuda')
            elif pattern=='signed-zeros':base=torch.where(b%2==0,torch.zeros(nb,device='cuda'),-torch.zeros(nb,device='cuda'))
            else:base=((b*37+11)%97).float()-48
            scores=base.repeat(rows,1);before=digest(scores)
            position=torch.tensor([pos],device='cuda',dtype=torch.int32)
            original=SimpleNamespace(scores=scores,budget=2048,ratio=4,idw=2052,nb=nb,
                ids=torch.full((rows,2052),-1515870811,device='cuda',dtype=torch.int32),
                nk=torch.full((rows,),-1515870811,device='cuda',dtype=torch.int32),
                sparse=torch.full((rows,),-1515870811,device='cuda',dtype=torch.int32))
            native=[torch.full_like(original.ids,-1515870811),torch.full_like(original.nk,-1515870811),
                    torch.full_like(original.sparse,-1515870811),torch.full_like(original.nk,-1515870811)]
            attention._launch_select(original,position,rows,(context+3)//4)
            args=Args(1,ct.sizeof(Args),rows,capacity,context,2048,4,stream.cuda_stream,
                span(position),span(scores),*[span(t) for t in native])
            error=Error();code=call(ct.byref(args),ct.byref(error))
            if code:raise RuntimeError('Native selector refused: '+error.message.decode())
            stream.synchronize()
            assert torch.equal(native[0],original.ids) and torch.equal(native[1],original.nk) and torch.equal(native[2],original.sparse)
            assert torch.count_nonzero(native[3]).item()==0 and digest(scores)==before and position.item()==pos
            controls.append({'context_bound':context,'capacity':capacity,'rows':rows,'position':pos,'pattern':pattern,
                'tile_blocks':0 if context<=131072 else 4096 if rows>=64 else 8192,
                'warps':8 if context>131072 and rows>=64 else 16,'ids_exact':True,'counts_exact':True,'sparse_exact':True,
                'native_status_zero':True,'inputs_immutable':True,'scores_sha256':before,
                'ids_sha256':digest(native[0]),'counts_sha256':digest(native[1]),'sparse_sha256':digest(native[2])})
            (a.output/'original-selector-controls.json').write_text(json.dumps({'exit_code':0,'scope':__doc__,
                'controls':controls,'algorithmic_parity_accepted':False,'whole_model_qualified':False,'timings_usable':False},indent=2)+'\n')
            print(json.dumps(controls[-1]),flush=True)
print(json.dumps({'exit_code':0,'controls':len(controls),'whole_model_qualified':False,'timings_usable':False}),flush=True)
