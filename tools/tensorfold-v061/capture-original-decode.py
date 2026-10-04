# SPDX-License-Identifier: MIT
"""Observe computed fields of the unchanged original's first AR decode step."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--moe',action='store_true',help='Observe first decode MoE inputs, computed intermediates and writeback')
p.add_argument('--position',type=int,default=65,choices=range(65,162),help='Position of selected decode logits for the fixed64-token prompt')
p.add_argument('--recurrent',action='store_true',help='Observe computed K/V/G/beta and first layer committed input state after any pending fold')
p.add_argument('--all-moe',action='store_true',help='Observe every layer MoE and its writeback at the selected position')
p.add_argument('--second-state',action='store_true',help='Observe the second linear layer committed state instead of the first')
p.add_argument('--trace-frontier',action='store_true',help='Observe linear layer1 input frontier and computed fields at every preceding AR decode')
p.add_argument('--ple-intermediates',action='store_true',help='Observe selected PLE immutable inputs and computed fields')
p.add_argument('--ple-weights',action='store_true',help='Observe packed key/value projection weights and split-K dispatch')
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();OUT=a.output;DEST=OUT/'original-activations'
selected=a.position-64
if a.all_moe and not a.moe:p.error('--all-moe requires --moe')
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(a.adapter_root),str(a.model),262144,5,6,.6,'int8',
                  version='v0.6.1',vision=True,source_root=str(a.source_root))
import torch
from tensorfold.families.qwen4_exp.cuda import forward,glue
counts={'hc':0,'ple':0,'gdn':0,'embedding':0,'finish':0}
originals={name:getattr(forward,name) for name in ('_embed','hc_block','_readout','ple_block','gdn_block','finish','moe_block')}
original_writeback=glue.hc_writeback
moe_calls=0;writeback_captured=0


def snapshot(kind,ordinal,field,tensor,destination=DEST):
    assert tensor.shape[0]==1
    t=tensor.detach().contiguous()
    if t.dtype==torch.bfloat16:
        dtype='bf16';raw=t.view(torch.int16).cpu().numpy().tobytes()
    else:
        assert t.dtype in (torch.float32,torch.int32)
        dtype='i32' if t.dtype==torch.int32 else 'f32';raw=t.cpu().numpy().tobytes()
    (destination/f'{kind}-{ordinal:03d}-{field}.{dtype}').write_bytes(raw)


def capture_hc(b,h,inject):
    ordinal=counts['hc'];counts['hc']+=1
    if not selected*97<=ordinal<(selected+1)*97:return
    assert not b.prefill
    fields={'h':h[:1],'pss':b.pss[:1],'normed':b.normed[:1],'act':b.act[:1],
            'act_sums':b.xs_act[:1],'mixed':b.mixed[:1],'mix_sums':b.xs_mixed[:1]}
    if inject is not None:fields['inject']=inject[:1]
    # Fused decode produces neither b.up nor b.xs_normed nor b.dn. Their
    # untouched scratch is excluded; only computed fields are witnesses.
    for name,tensor in fields.items():snapshot('hc',ordinal-selected*97,name,tensor)


def embed(*args,**kwargs):
    ordinal=counts['embedding'];counts['embedding']+=1
    result=originals['_embed'](*args,**kwargs)
    if ordinal==selected:snapshot('embedding',0,'h',result)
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
    if ordinal==selected:snapshot('ple',0,'before',b.h[:1])
    if ordinal==selected and a.ple_weights:
        from tensorfold.families.qwen4_exp.cuda import qmm
        for name in ('key','value'):
            q=getattr(layer.ple,name)
            for field,tensor in (('words',q.weight.view(torch.int32)),('scales',q.scales),('biases',q.biases)):
                snapshot('ple',0,name+'-'+field,tensor.reshape(1,-1))
            print(json.dumps({'event':'ple_projection_capture','projection':name,'n':q.n,'k':q.k,'mode':0,
                              'split_k':qmm.split_for(q.n,q.k)}),flush=True)
    if ordinal==selected and a.ple_intermediates:
        p=layer.ple;heads=p.ngram.heads;assert not b.prefill and rows==1
        fields=(('words',b.ple_w[:heads].reshape(1,-1)),('scales',b.ple_s[:heads].reshape(1,-1)),
                ('biases',b.ple_b[:heads].reshape(1,-1)),('nk',p.norm_key.reshape(1,-1)),
                ('nq',p.norm_query.reshape(1,-1)),('nc',p.norm_conv.reshape(1,-1)),
                ('cw',p.conv.reshape(1,-1)),('tail',segs[0][0].ple_tail.reshape(1,-1)))
        for field,tensor in fields:snapshot('ple',0,field,tensor)
    result=originals['ple_block'](layer,w,segs,b,rows)
    if ordinal==selected:snapshot('ple',0,'after',b.h[:1])
    if ordinal==selected and a.ple_intermediates:
        fields=(('x',b.ple_emb[:1]),('xs',b.xs_ple[:1]),('keys',b.ple_keys[:1]),('values',b.ple_vals[:1]),
                ('gated',b.ple_gated[:1]),('pss',b.ple_pss[:1]),('nrow',b.ple_nrow[:1]))
        for field,tensor in fields:snapshot('ple',0,field,tensor)
    return result


def gdn(layer,w,segs,b,rows,*args,**kwargs):
    ordinal=counts['gdn'];counts['gdn']+=1
    result=originals['gdn_block'](layer,w,segs,b,rows,*args,**kwargs)
    if a.trace_frontier and 36<=ordinal<(selected+1)*36 and ordinal%36==1:
        assert not b.prefill and rows==1
        st=segs[0][0];li=st.lin_index[layer.index];assert li==1
        tables=b.gdn_tables;sc=tables.scratch;cur=tables.cur
        fields=(('state-in',st.rec[st.cur[li],li].unsqueeze(0)),('conv-in',st.conv[li].unsqueeze(0)),
                ('projection',b.proj[li,:1]),('k',sc.k[cur,li,:1]),('v',sc.v[cur,li,:1]),
                ('g',sc.g[cur,li,:1]),('beta',sc.beta[cur,li,:1]),('output',b.gout[:1]),('sums',b.gxs[:1]))
        for field,tensor in fields:
            snapshot(f'prefix-{64+ordinal//36:03d}-gdn',li,field,tensor,destination=OUT/'original-frontier')
    if selected*36<=ordinal<(selected+1)*36:
        assert not b.prefill and rows==1
        li=segs[0][0].lin_index[layer.index]
        for field,tensor in (('projection',b.proj[li,:1]),('output',b.gout[:1]),('sums',b.gxs[:1])):
            snapshot('gdn',ordinal-selected*36,field,tensor)
        if a.recurrent:
            tables=b.gdn_tables;sc=tables.scratch;cur=tables.cur
            for field,tensor in (('k',sc.k[cur,li,:1]),('v',sc.v[cur,li,:1]),('g',sc.g[cur,li,:1]),('beta',sc.beta[cur,li,:1])):
                snapshot('gdn',ordinal-selected*36,field,tensor)
            if ordinal==selected*36+(1 if a.second_state else 0):
                st=segs[0][0]
                # The original folds last round's accepted row into this state
                # before computing the current row. Native already committed
                # it at previous completion; these are the same input frontier.
                snapshot('gdn',li,'state-in',st.rec[st.cur[li],li].unsqueeze(0))
                snapshot('gdn',li,'conv-in',st.conv[li].unsqueeze(0))
                print(json.dumps({'event':'gdn_state_capture','position':a.position,'linear_layer':li,'pending_fold':tables.folds,
                                  'state_frontier':'Current row input after previous accepted rows'}),flush=True)
    return result


def finish(*args,**kwargs):
    ordinal=counts['finish'];counts['finish']+=1
    result=originals['finish'](*args,**kwargs)
    if ordinal==selected:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        (DEST/'logits.bf16').write_bytes(result.detach().view(torch.int16).cpu().numpy().tobytes())
    return result


def moe(layer,w,b,rows):
    global moe_calls
    ordinal=moe_calls;moe_calls+=1
    observe=selected*48<=ordinal<selected*48+(48 if a.all_moe else 1)
    if observe:snapshot('moe',ordinal-selected*48,'x',b.mixed[:1])
    result=originals['moe_block'](layer,w,b,rows)
    if observe:
        assert rows==1 and not b.prefill and result[0]==2
        buf=b.moe
        assert buf.y.dtype==torch.bfloat16
        for field,tensor in (('logits',buf.logits[:1]),('picks',buf.pick[:1]),('weights',buf.wts[:1]),('act',buf.act[:1]),('y',buf.y[:1])):
            snapshot('moe',ordinal-selected*48,field,tensor)
    return result


def writeback(h,hout,pss,streams,mode,branch=None,inject=None,y=None,wts=None,**kwargs):
    global writeback_captured
    observe=selected*48<moe_calls<=selected*48+(48 if a.all_moe else 1) and mode==2 and writeback_captured!=moe_calls
    if observe:
        assert h.shape==(1,10240) and streams==4 and y.dtype==torch.bfloat16
        snapshot('moe-wb',moe_calls-selected*48-1,'h',h);snapshot('moe-wb',moe_calls-selected*48-1,'inject',inject[:1]);writeback_captured=moe_calls
    result=original_writeback(h,hout,pss,streams,mode,branch=branch,inject=inject,y=y,wts=wts,**kwargs)
    if observe:
        snapshot('moe-wb',moe_calls-selected*48-1,'hout',hout[:1]);snapshot('moe-wb',moe_calls-selected*48-1,'pss',pss[:1])
    return result


for name,function in (('_embed',embed),('hc_block',hc_block),('_readout',mixer),('ple_block',ple),('gdn_block',gdn),('finish',finish)):
    setattr(forward,name,function)
if a.moe:forward.moe_block=moe;glue.hc_writeback=writeback
try:
    ids=[int(t) for t in (OUT/'prose.tokens').read_text().split()];assert len(ids)==64
    result=engine.run(ids,selected+1,1,1,20,.95,1234,False)
    assert counts=={'hc':(selected+1)*97,'ple':selected+1,'gdn':(selected+1)*36,'embedding':selected+1,'finish':selected+1},counts
    if a.moe:assert moe_calls==(selected+1)*48 and writeback_captured==selected*48+(48 if a.all_moe else 1)
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    for name,function in originals.items():setattr(forward,name,function)
    glue.hc_writeback=original_writeback
    engine.close()
print(json.dumps({'exit_code':0,'scope':'First original AR decode diagnostic; unchanged numerical functions, no performance evidence','counts':counts}),flush=True)
