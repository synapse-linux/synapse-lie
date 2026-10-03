# SPDX-License-Identifier: MIT
"""Run original output projection/writeback on hash-verified saved GPU inputs."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('source','model','input','output'):
    p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.source/'third_party/tensorfold-path/src'))
import numpy as np
import torch
from tensorfold.families.qwen4_exp.cuda import qmm,glue
from tensorfold.families.qwen4_exp.cuda.reader import _Reader


def load(name,shape,dtype):
    data=np.frombuffer((a.input/name).read_bytes(),dtype=np.uint16 if dtype==torch.bfloat16 else np.float32).copy()
    return torch.from_numpy(data).view(dtype).reshape(shape).to('cuda')


def save(name,tensor):
    t=tensor.contiguous().detach()
    data=t.view(torch.int16).cpu().numpy().tobytes() if t.dtype==torch.bfloat16 else t.cpu().numpy().tobytes()
    (a.output/name).write_bytes(data)


reader=_Reader(a.model,'cuda')
prefix='language_model.model.layers.0.linear_attn.out_proj'
q=qmm.make_q4(*(reader.get(prefix+'.'+suffix) for suffix in ('weight','scales','biases')))
assert q.n==2560 and q.k==6144 and q.layout=='frag'
packed=q.weight.detach().view(torch.int32).cpu().numpy().tobytes()+q.scales.detach().view(torch.int16).cpu().numpy().tobytes()+q.biases.detach().view(torch.int16).cpu().numpy().tobytes()
(a.output/'original-packed.bin').write_bytes(packed)
x=load('gdn-000-output.bf16',(64,6144),torch.bfloat16)
xs=load('gdn-000-sums.f32',(64,192),torch.float32)
h=load('hc-000-h.bf16',(64,10240),torch.bfloat16)
inject=load('hc-000-inject.bf16',(64,4),torch.bfloat16)
for name,operation in (('prefill',qmm.prefill_matmul),('affine',qmm.matmul)):
    branch=operation(x,q,xs);assert branch.shape==(64,2560) and branch.dtype==torch.bfloat16
    hout=torch.empty_like(h);pss=torch.empty((64,10,4),dtype=torch.float32,device='cuda')
    glue.hc_writeback(h,hout,pss,4,1,branch=branch,inject=inject)
    save(name+'-branch.bf16',branch);save(name+'-h.bf16',hout);save(name+'-pss.f32',pss)
    print(json.dumps({'event':'projection_capture','backend':'unchanged-original','mode':name,'rows':64,'n':2560,'k':6144}),flush=True)
