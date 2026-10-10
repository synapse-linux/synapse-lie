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
from tensorfold.families.qwen4_exp.cuda.reader import _Reader, norms_around_one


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

# Call the original normalization directly on the same retained GPU inputs.
config=json.loads((a.model/'config.json').read_text())
config=config.get('text_config',config)
epsilon=float(config['rms_norm_eps'])
around_one=norms_around_one(reader,'language_model.model.',list(range(int(config['num_hidden_layers']))))
scale=reader.get('language_model.model.layers.0.mlp_hyper_connection.hc_norm.weight').float()
if not around_one:scale=1.0+scale
scale=scale.contiguous()
h=load('hc-001-h.bf16',(64,10240),torch.bfloat16)
pss=load('hc-001-pss.f32',(64,10,4),torch.float32)
normed=torch.empty_like(h);sums=torch.empty((64,320),device='cuda',dtype=torch.float32)
glue.hc_normed(h,pss,scale,normed,sums,4,epsilon)
save('norm-scale.f32',scale);save('norm-output.bf16',normed);save('norm-sums.f32',sums)
print(json.dumps({'event':'norm_capture','backend':'unchanged-original','rows':64,'dims':2560,'streams':4,'epsilon':epsilon,'around_one':bool(around_one)}),flush=True)
