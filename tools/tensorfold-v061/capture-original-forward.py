# SPDX-License-Identifier: MIT
"""Observe unchanged original numerical functions, including DeltaNet rows."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--version',choices=('v0.3.6.3','v0.6.1'),required=True)
p.add_argument('--early-full',action='store_true',help='Capture every row of the first eight HCs and first three DeltaNet stages')
a=p.parse_args()
OUT=a.output;DEST=OUT/'original-activations'
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(a.adapter_root),str(a.model),262144,5,6,.6,'int8',version=a.version,vision=a.version=='v0.6.1',source_root=str(a.source_root))
import torch
from tensorfold.families.qwen4_exp.cuda import forward,gdn_io
from tensorfold.cuda.kernels import gdn as shared_gdn

counts={'hc':0,'ple':0,'gdn_front':0,'gdn_chain':0,'gdn_back':0,'gdn_block':0}


def snapshot(kind,ordinal,field,tensor,rows,all_rows=False):
    t=tensor[:rows] if all_rows else tensor[rows-1:rows]
    t=t.contiguous().detach()
    if t.dtype==torch.bfloat16:
        dtype='bf16';raw=t.view(torch.int16).cpu().numpy().tobytes()
    else:
        assert t.dtype==torch.float32
        dtype='f32';raw=t.cpu().numpy().tobytes()
    (DEST/f'{kind}-{ordinal:03d}-{field}.{dtype}').write_bytes(raw)
    print(json.dumps({'event':'activation','kind':kind,'ordinal':ordinal,'field':field,'rows':rows,
                      'captured_rows':rows if all_rows else 1,'row_bytes':len(raw)//(rows if all_rows else 1),'dtype':dtype}),flush=True)


def capture_hc(hc,b,h,rows,inject):
    ordinal=counts['hc'];counts['hc']+=1;all_rows=ordinal<(8 if a.early_full else 2)
    assert b.prefill
    fields={'h':h,'pss':b.pss,'normed':b.normed,'norm_sums':b.xs_normed,
            'act':b.act,'act_sums':b.xs_act,'up':b.up,'mixed':b.mixed,'mix_sums':b.xs_mixed}
    if a.version=='v0.3.6.3':
        fields['down']=b.dn if hc.down.n==b.dn.shape[1] else b.dn_mix
    # v0.6.1's split down projection feeds activation directly; b.dn may be
    # untouched scratch, so it must not be presented as a computed down value.
    if inject is not None:fields['inject']=inject
    for field,tensor in fields.items():snapshot('hc',ordinal,field,tensor,rows,all_rows)


originals={name:getattr(forward,name) for name in ('_embed','_readout','ple_block','finish','gdn_block')}
if a.version=='v0.6.1':originals['hc_block']=forward.hc_block
gdn_originals={name:getattr(gdn_io,name) for name in ('front','back')}
chain_original=shared_gdn.chain


def embed(w,ids,copies,out):
    result=originals['_embed'](w,ids,copies,out)
    snapshot('embedding',0,'h',result,len(ids),True)
    return result


def readout(hc,b,h,rows,eps,streams,low,inject):
    result=originals['_readout'](hc,b,h,rows,eps,streams,low,inject)
    capture_hc(hc,b,h,rows,inject)
    return result


def hc_block(hc,b,rows,eps,streams,low,mode,inject_prev,inject_out,h,branch=None,y=None,wts=None):
    result=originals['hc_block'](hc,b,rows,eps,streams,low,mode,inject_prev,inject_out,h,branch=branch,y=y,wts=wts)
    # Its fallback calls _readout; that observer is restricted to the final
    # mixer below, so each HC is captured exactly once in either dispatch path.
    capture_hc(hc,b,h,rows,inject_out if hc.inject else None)
    return result


def mixer_readout(hc,b,h,rows,eps,streams,low,inject):
    result=originals['_readout'](hc,b,h,rows,eps,streams,low,inject)
    if inject is None:capture_hc(hc,b,h,rows,inject)
    return result


def ple(layer,w,segs,b,rows):
    ordinal=counts['ple'];counts['ple']+=1
    snapshot('ple',ordinal,'before',b.h,rows,ordinal==0)
    result=originals['ple_block'](layer,w,segs,b,rows)
    snapshot('ple',ordinal,'after',b.h,rows,ordinal==0)
    return result


def finish(*args,**kwargs):
    result=originals['finish'](*args,**kwargs)
    assert result.shape==(1,248320) and result.dtype==torch.bfloat16
    (DEST/'logits.bf16').write_bytes(result.detach().view(torch.int16).cpu().numpy().tobytes())
    return result


def front(*args,**kwargs):
    ordinal=counts['gdn_front'];counts['gdn_front']+=1
    result=gdn_originals['front'](*args,**kwargs)
    for name,tensor in zip(('q','k','v','g','beta'),result):snapshot('gdn',ordinal,name,tensor,tensor.shape[0],ordinal<(3 if a.early_full else 1))
    return result


def chain(*args,**kwargs):
    ordinal=counts['gdn_chain'];counts['gdn_chain']+=1
    result=chain_original(*args,**kwargs)
    snapshot('gdn',ordinal,'y',result,result.shape[0],ordinal<(3 if a.early_full else 1))
    return result


def back(y,p,norm,eps,out,xs):
    ordinal=counts['gdn_back'];counts['gdn_back']+=1
    result=gdn_originals['back'](y,p,norm,eps,out,xs)
    snapshot('gdn',ordinal,'output',out,out.shape[0],ordinal<(3 if a.early_full else 1))
    snapshot('gdn',ordinal,'sums',xs,out.shape[0],ordinal<(3 if a.early_full else 1))
    return result


def gdn_block(layer,w,segs,b,rows,*args,**kwargs):
    ordinal=counts['gdn_block'];counts['gdn_block']+=1
    result=originals['gdn_block'](layer,w,segs,b,rows,*args,**kwargs)
    snapshot('gdn',ordinal,'projection',b.proj[0],rows,ordinal<(3 if a.early_full else 1))
    return result


for name,function in (('_embed',embed),('_readout',readout if a.version=='v0.3.6.3' else mixer_readout),('ple_block',ple),('finish',finish),('gdn_block',gdn_block)):
    setattr(forward,name,function)
if a.version=='v0.6.1':forward.hc_block=hc_block
gdn_io.front=front;gdn_io.back=back;shared_gdn.chain=chain
try:
    ids=[int(t) for t in (OUT/'prose.tokens').read_text().split()]
    assert len(ids)==64
    result=engine.run(ids,1,1,1,20,.95,1234,False)
    expected_ple=sum(layer.ple is not None for layer in engine.engine.multi.w.layers)
    assert counts=={'hc':97,'ple':expected_ple,'gdn_front':36,'gdn_chain':36,'gdn_back':36,'gdn_block':36},counts
    (OUT/'original.json').write_text(result+'\n')
    (OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    for name,function in originals.items():setattr(forward,name,function)
    for name,function in gdn_originals.items():setattr(gdn_io,name,function)
    shared_gdn.chain=chain_original
    engine.close()
print(json.dumps({'exit_code':0,'scope':'Original GPU capture only, no performance evidence','counts':counts}),flush=True)
