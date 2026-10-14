# SPDX-License-Identifier: MIT
"""Read-only 4K original prefill frontier; original numerical functions unchanged."""
from pathlib import Path
import argparse
import json
import os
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
from tensorfold.families.qwen4_exp.cuda import attention,forward,glue,gdn_io
from tensorfold.cuda.kernels import gdn as shared_gdn
counts={'prep':0,'pool':0,'scores':0,'attention':0,'hc':0}
originals={name:getattr(attention,name) for name in ('qsa_pool','qsa_rows','attention')}
original_prep=glue.attn_prep;original_hc=forward.hc_block
original_gdn=forward.gdn_block;original_front=gdn_io.front;original_chain=shared_gdn.chain;original_finish=forward.finish
original_moe=forward.moe_block;moe_calls=0;moe_only=bool(os.getenv('LIE_MOE_PREFIX_CAPTURE'))
gdn_calls=0;active_gdn=None;gdn_only=bool(os.getenv('LIE_GDN_PREFIX_CAPTURE'));attn_hc=bool(os.getenv('LIE_ATTN_HC_PREFIX_CAPTURE'))


def snapshot(kind,ordinal,field,tensor):
    if moe_only:
        keep=kind=='sampling' or (kind=='hc' and 167<=ordinal<=168) or (kind in ('moe','moe-wb') and ordinal==83)
        if not keep:return
    elif attn_hc:
        keep=kind=='sampling' or (kind=='hc' and 166<=ordinal<=168) or (kind=='attn' and 160<=ordinal<=167) or (kind=='prep' and ordinal==20)
        if not keep:return
    elif gdn_only and kind not in ('gdn','sampling') and (kind!='hc' or ordinal!=168):return
    t=tensor.detach().contiguous()
    raw=t.view(torch.int16).cpu().numpy().tobytes() if t.dtype==torch.bfloat16 else t.cpu().numpy().tobytes()
    (DEST/f'{kind}-{ordinal:03d}-{field}.bin').write_bytes(raw)


def prep(p,pos0,q_scale,k_scale,i_scale,inv_freq,q,kc,vc,iq,ikc,eps,**kwargs):
    call=counts['prep'];counts['prep']+=1
    pos=int(pos0.item());assert call<24 and p.shape==(2048,13952) and pos==call//12*2048 and kwargs['bits']==8
    snapshot('prep',call,'projected-last',p[2047])
    if call%12==0 or (attn_hc and call==20):
        for field,t in (('projected',p),('q-scale',q_scale),('k-scale',k_scale),('i-scale',i_scale),('inv-freq',inv_freq)):
            snapshot('prep',call,field,t)
    result=original_prep(p,pos0,q_scale,k_scale,i_scale,inv_freq,q,kc,vc,iq,ikc,eps,**kwargs)
    snapshot('prep',call,'iq',iq[:2048]);snapshot('prep',call,'ikc',ikc[:pos+2048])
    if call%12==0 or (attn_hc and call==20):
        start=0 if attn_hc and call==20 else pos
        for field,t in (('q',q[:2048]),('kc',kc[start:pos+2048]),('vc',vc[start:pos+2048]),
                        ('ks',kwargs['ks'][start:pos+2048]),('vs',kwargs['vs'][start:pos+2048])):
            snapshot('prep',call,field,t)
    return result


def pool(ikc,pooled,pos0,scale,inv_freq,eps,scratch,rows,**kwargs):
    call=counts['pool'];counts['pool']+=1
    pos=int(pos0.item());assert call<24 and pos==call//12*2048 and rows==2048 and scratch.nb==65538
    result=originals['qsa_pool'](ikc,pooled,pos0,scale,inv_freq,eps,scratch,rows,**kwargs)
    snapshot('pool',call,'pooled',pooled[:(pos+rows)//4]);snapshot('pool',call,'scale',scale)
    return result


def scores(iq,pooled,pos0,scratch,rows,**kwargs):
    call=counts['scores'];counts['scores']+=1
    pos=int(pos0.item());assert call<192 and pos==call//96*2048+call%8*256 and rows==256
    result=originals['qsa_rows'](iq,pooled,pos0,scratch,rows,**kwargs)
    if call>=96 and call%8==7:snapshot('pool',call//8,'scores-last',scratch.scores[255,:1024])
    return result


def attend(q,kc,vc,pos0,scratch,rows,scale,out=None,**kwargs):
    call=counts['attention'];counts['attention']+=1;assert call<192 and rows==256
    result=originals['attention'](q,kc,vc,pos0,scratch,rows,scale,out=out,**kwargs)
    if attn_hc:
        snapshot('attn',call,'out',result[:256])
        if not moe_only and 160<=call<=167:
            packed=torch.zeros((256,2052),dtype=torch.int32)
            for row,(count,sparse) in enumerate(zip(scratch.nk[:256].cpu().tolist(),scratch.sparse[:256].cpu().tolist())):
                assert 0<count<=2051 and sparse in (0,1)
                if sparse:packed[row,:count].copy_(scratch.ids[row,:count].cpu())
            snapshot('attn',call,'ids-used',packed)
        snapshot('attn',call,'counts',scratch.nk[:256]);snapshot('attn',call,'sparse',scratch.sparse[:256])
    snapshot('attn',call,'out-last',result[255]);return result


def hc(hc,b,rows,*args,**kwargs):
    selected=moe_only and counts['hc']==168
    if selected:
        assert len(args)>=7 and args[3]==2 and moe_calls==84
        snapshot('moe-wb',83,'h',args[6][:rows]);snapshot('moe-wb',83,'inject',args[4][:rows])
    result=original_hc(hc,b,rows,*args,**kwargs)
    call=counts['hc'];counts['hc']+=1;assert call<192 and rows==2048
    all_rows=call%96==0 or (gdn_only and call==168) or (attn_hc and 166<=call<=168)
    snapshot('hc',call,'normed',b.normed[:rows] if all_rows else b.normed[rows-1])
    snapshot('hc',call,'mixed',b.mixed[:rows] if all_rows else b.mixed[rows-1])
    if attn_hc:
        assert len(args)>=7
        snapshot('hc',call,'h',args[6][:rows]);snapshot('hc',call,'pss',b.pss[:rows])
    if moe_only:snapshot('hc',call,'inject',args[5][:rows])
    if selected:
        snapshot('moe-wb',83,'hout',args[6][:rows]);snapshot('moe-wb',83,'pss',b.pss[:rows])
    snapshot('hc',call,'mix-sums',b.xs_mixed[rows-1]);return result


def moe(layer,w,b,rows):
    global moe_calls
    call=moe_calls;moe_calls+=1
    selected=moe_only and call==83
    if selected:
        assert layer.index==35 and rows==2048 and b.prefill
        snapshot('moe',call,'x',b.mixed[:rows])
    result=original_moe(layer,w,b,rows)
    if selected:
        assert result[0]==2 and b.moe.y.dtype==torch.bfloat16
        buf=b.moe
        for field,t in (('logits',buf.logits[:rows]),('picks',buf.pick[:rows]),('weights',buf.wts[:rows]),
                        ('act',buf.act[:rows]),('y',buf.y[:rows])):
            snapshot('moe',call,field,t)
    return result


def gdn(layer,w,segs,b,rows,*args,**kwargs):
    global gdn_calls,active_gdn
    call=gdn_calls;gdn_calls+=1
    if not gdn_only or call%36!=27:return original_gdn(layer,w,segs,b,rows,*args,**kwargs)
    assert layer.index==36 and rows==2048 and len(segs)==1 and b.prefill
    active_gdn=call//36;st=segs[0][0];li=st.lin_index[layer.index];cur=st.cur[li];g=layer.gdn
    for field,t in (('input',b.mixed[:rows]),('mix-sums',b.xs_mixed[:rows]),('state-in',st.rec[cur,li]),('conv-in',st.conv[li]),
                    ('conv-weight',g.conv),('a-log',g.a_log),('dt-bias',g.dt_bias),('norm',g.norm)):
        snapshot('gdn',active_gdn,field,t)
    try:
        result=original_gdn(layer,w,segs,b,rows,*args,**kwargs)
        mode,branch=result;assert mode==1 and branch.shape==(2048,2560) and branch.dtype==torch.bfloat16
        for field,t in (('branch',branch),('state-out',st.rec[st.cur[li],li]),('conv-out',st.conv[li]),('output',b.gout[:rows]),('sums',b.gxs[:rows])):
            snapshot('gdn',active_gdn,field,t)
        return result
    finally:active_gdn=None


def front(p,*args,**kwargs):
    if active_gdn is not None:snapshot('gdn',active_gdn,'projection',p)
    result=original_front(p,*args,**kwargs)
    if active_gdn is not None:
        for field,t in zip(('q','k','v','g','beta'),result):snapshot('gdn',active_gdn,field,t)
    return result


def chain(*args,**kwargs):
    result=original_chain(*args,**kwargs)
    if active_gdn is not None:snapshot('gdn',active_gdn,'y',result)
    return result


def finish(*args,**kwargs):
    result=original_finish(*args,**kwargs)
    if (gdn_only or os.getenv('LIE_FULL_PREFIX_CAPTURE')) and result is not None:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        snapshot('sampling',0,'logits',result)
    return result


attention.qsa_pool=pool;attention.qsa_rows=scores;attention.attention=attend
glue.attn_prep=prep;forward.hc_block=hc
forward.gdn_block=gdn;gdn_io.front=front;shared_gdn.chain=chain;forward.finish=finish;forward.moe_block=moe
try:
    ids=[int(word) for word in (OUT/'prompt.tokens').read_text().split()];assert len(ids)==4096
    result=engine.run(ids,1,1,0,20,.95,1234,False)
    assert counts=={'prep':24,'pool':24,'scores':192,'attention':192,'hc':192},counts
    assert gdn_calls==72,gdn_calls
    assert moe_calls==96,moe_calls
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    for name,function in originals.items():setattr(attention,name,function)
    glue.attn_prep=original_prep;forward.hc_block=original_hc
    forward.gdn_block=original_gdn;gdn_io.front=original_front;shared_gdn.chain=original_chain;forward.finish=original_finish;forward.moe_block=original_moe;engine.close()
print(json.dumps({'exit_code':0,'scope':'Read-only 4K prompt frontier, not performance evidence','counts':counts}),flush=True)
