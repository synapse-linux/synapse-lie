# SPDX-License-Identifier: MIT
"""Observe computed fields of the unchanged original's first AR decode step."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();OUT=a.output;DEST=OUT/'original-activations'
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(a.adapter_root),str(a.model),262144,5,6,.6,'int8',
                  version='v0.6.1',vision=True,source_root=str(a.source_root))
import torch
from tensorfold.families.qwen4_exp.cuda import forward
counts={'hc':0,'ple':0,'gdn':0,'embedding':0,'finish':0}
originals={name:getattr(forward,name) for name in ('_embed','hc_block','_readout','ple_block','gdn_block','finish')}


def snapshot(kind,ordinal,field,tensor):
    assert tensor.shape[0]==1
    t=tensor.detach().contiguous()
    if t.dtype==torch.bfloat16:
        dtype='bf16';raw=t.view(torch.int16).cpu().numpy().tobytes()
    else:
        assert t.dtype==torch.float32
        dtype='f32';raw=t.cpu().numpy().tobytes()
    (DEST/f'{kind}-{ordinal:03d}-{field}.{dtype}').write_bytes(raw)


def capture_hc(b,h,inject):
    ordinal=counts['hc'];counts['hc']+=1
    if not 97<=ordinal<194:return
    assert not b.prefill
    fields={'h':h[:1],'pss':b.pss[:1],'normed':b.normed[:1],'act':b.act[:1],
            'act_sums':b.xs_act[:1],'mixed':b.mixed[:1],'mix_sums':b.xs_mixed[:1]}
    if inject is not None:fields['inject']=inject[:1]
    # Fused decode produces neither b.up nor b.xs_normed nor b.dn. Their
    # untouched scratch is excluded; only computed fields are witnesses.
    for name,tensor in fields.items():snapshot('hc',ordinal-97,name,tensor)


def embed(*args,**kwargs):
    ordinal=counts['embedding'];counts['embedding']+=1
    result=originals['_embed'](*args,**kwargs)
    if ordinal==1:snapshot('embedding',0,'h',result)
    return result


def hc_block(hc,b,rows,eps,streams,low,mode,inject_prev,inject_out,h,branch=None,y=None,wts=None):
    result=originals['hc_block'](hc,b,rows,eps,streams,low,mode,inject_prev,inject_out,h,branch=branch,y=y,wts=wts)
    capture_hc(b,h,inject_out if hc.inject else None)
    return result


def mixer(hc,b,h,rows,eps,streams,low,inject):
    result=originals['_readout'](hc,b,h,rows,eps,streams,low,inject)
    if inject is None:capture_hc(b,h,None)
    return result


def ple(layer,w,segs,b,rows):
    ordinal=counts['ple'];counts['ple']+=1
    if ordinal==1:snapshot('ple',0,'before',b.h[:1])
    result=originals['ple_block'](layer,w,segs,b,rows)
    if ordinal==1:snapshot('ple',0,'after',b.h[:1])
    return result


def gdn(layer,w,segs,b,rows,*args,**kwargs):
    ordinal=counts['gdn'];counts['gdn']+=1
    result=originals['gdn_block'](layer,w,segs,b,rows,*args,**kwargs)
    if 36<=ordinal<72:
        assert not b.prefill and rows==1
        li=segs[0][0].lin_index[layer.index]
        for field,tensor in (('projection',b.proj[li,:1]),('output',b.gout[:1]),('sums',b.gxs[:1])):
            snapshot('gdn',ordinal-36,field,tensor)
    return result


def finish(*args,**kwargs):
    ordinal=counts['finish'];counts['finish']+=1
    result=originals['finish'](*args,**kwargs)
    if ordinal==1:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        (DEST/'logits.bf16').write_bytes(result.detach().view(torch.int16).cpu().numpy().tobytes())
    return result


for name,function in (('_embed',embed),('hc_block',hc_block),('_readout',mixer),('ple_block',ple),('gdn_block',gdn),('finish',finish)):
    setattr(forward,name,function)
try:
    ids=[int(t) for t in (OUT/'prose.tokens').read_text().split()];assert len(ids)==64
    result=engine.run(ids,2,1,1,20,.95,1234,False)
    assert counts=={'hc':194,'ple':2,'gdn':72,'embedding':2,'finish':2},counts
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    for name,function in originals.items():setattr(forward,name,function)
    engine.close()
print(json.dumps({'exit_code':0,'scope':'First original AR decode diagnostic; unchanged numerical functions, no performance evidence','counts':counts}),flush=True)
