# SPDX-License-Identifier: MIT
"""Read-only original model and complete prompt pool/window dispatch, plus prior numerical witnesses."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();OUT=a.output;DEST=OUT/'original-activations'
PROMPT=131072;OUTPUTS=256;LAST=PROMPT+OUTPUTS-1
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(a.adapter_root),str(a.model),262144,5,6,.6,'int8',
                  version='v0.6.1',vision=True,source_root=str(a.source_root))
import torch
from tensorfold.families.qwen4_exp.cuda import forward,multi,gdn_multi
originals={name:getattr(forward,name) for name in ('finish','gdn_block','commit')}
original_multi_commit=multi.commit
counts={'logits':0,'prefill':0,'decode':0,'linear_inputs':0,'pending_keeps':0}
# MultiDecoder.warm() already ran one synthetic decode before these hooks.
# Physical scratch labels therefore start at 1, unlike a fresh native owner.
# Preserve that original state; compare request-relative bank parity and record
# both actual physical labels separately. Compare every bank's live bytes.
initial_scratch_parity=engine.engine.multi.gdn.parity
assert initial_scratch_parity in (0,1)
last_table=None
last_held=None
last_y=None
original_tree=gdn_multi.shared.tree
def tree(*args,**kwargs):
    global last_y
    last_y=original_tree(*args,**kwargs);return last_y
gdn_multi.shared.tree=tree
original_keep=gdn_multi.keep
def keep(t,kept):
    global last_table,last_held
    assert t.cur==initial_scratch_parity^(counts['pending_keeps']&1)
    assert list(kept)==[1] and len(t.segs)==1
    last_table=t;last_held=original_keep(t,kept)
    counts['pending_keeps']+=1
    assert t.scratch.parity==initial_scratch_parity^(counts['pending_keeps']&1)
    return last_held
gdn_multi.keep=keep


def snapshot(name,tensor):
    t=tensor.detach().contiguous()
    # Byte views preserve BF16/F16/int8/F32 exactly; no numeric conversion.
    raw=t.view(torch.uint8).cpu().numpy().tobytes()
    with (DEST/(name+'.bin')).open('xb') as handle:handle.write(raw)


def capture_state(st,kind):
    first=0 if kind=='prefill' else PROMPT
    assert st.pos in (PROMPT,LAST) and len(st.lin_index)==36 and len(st.att_index)==12
    assert sorted(st.lin_index)==[i for i in range(48) if i%4!=3]
    assert sorted(st.att_index)==list(range(3,48,4))
    for layer,li in st.lin_index.items():
        if not first:
            snapshot(f'{kind}-layer-{layer:02d}-recurrent',st.rec[st.cur[li],li])
            snapshot(f'{kind}-layer-{layer:02d}-conv',st.conv[li])
    for layer,ai in st.att_index.items():
        cache=st.kc[ai];assert cache.bits==8
        for field,tensor in (('k',cache.k),('v',cache.v),('ks',cache.ks),('vs',cache.vs),('ikc',st.ikc[ai])):
            snapshot(f'{kind}-layer-{layer:02d}-{field}',tensor[first:st.pos])
        snapshot(f'{kind}-layer-{layer:02d}-pooled',st.pooled[ai][first//st.ratio:st.pos//st.ratio])
    snapshot(kind+'-ple-tail',st.ple_tail)
    history=st.ple_history;assert 1<=len(history)<=3 and history.dtype.name=='int64'
    with (DEST/(kind+'-history.bin')).open('xb') as handle:handle.write(history.tobytes())


def commit(w,st,b,rows,keep,at=0,states=True):
    result=originals['commit'](w,st,b,rows,keep,at=at,states=states)
    if st.pos==PROMPT:
        assert b.prefill and counts['prefill']==0
        capture_state(st,'prefill');counts['prefill']+=1
    if st.pos==LAST:
        assert not b.prefill and not states and counts['decode']==0
        # Cache/history use the preceding post-commit witness names. The
        # delayed recurrent state is captured separately below as pending.
        capture_state(st,'decode');counts['decode']+=1
        assert last_table is not None and last_held==[[0]],last_held
        assert counts['pending_keeps']==OUTPUTS-1,counts
        assert last_table.scratch.parity==initial_scratch_parity^1
        sc=last_table.scratch;bank=1-sc.parity
        for layer,li in st.lin_index.items():
            snapshot(f'pending-layer-{layer:02d}-recurrent',st.rec[st.cur[li],li])
            snapshot(f'pending-layer-{layer:02d}-other-recurrent',st.rec[1-st.cur[li],li])
            snapshot(f'pending-layer-{layer:02d}-conv',st.conv[li])
            snapshot(f'pending-layer-{layer:02d}-projection',b.proj[li,:1])
            for previous in (0,1):
                for name in ('k','v','g','beta'):
                    snapshot(f'pending-layer-{layer:02d}-{"previous-" if previous else ""}{name}',getattr(sc,name)[bank^previous,li,:1])
        snapshot('pending-final-q',sc.q[:1]);snapshot('pending-final-y',last_y)
        snapshot('pending-final-out',b.gout[:1]);snapshot('pending-final-xs',b.gxs[:1])
        assert len(set(st.cur))==1
        (DEST/'pending-state.json').write_text(json.dumps({'position':st.pos,'accepted_rounds':OUTPUTS-1,
            'pending_streams':1,'scratch_parity':sc.parity^initial_scratch_parity,
            'selected_bank':st.cur[0],'held_rows':last_held[0]},indent=2)+'\n')
    return result


def gdn(layer,w,segs,b,rows,*args,**kwargs):
    result=originals['gdn_block'](layer,w,segs,b,rows,*args,**kwargs)
    st=segs[0][0]
    if not b.prefill and st.pos==LAST-1:
        assert rows==1 and len(segs)==1 and b.gdn_tables.folds
        li=st.lin_index[layer.index]
        # The unchanged original tree has now folded the PREVIOUS accepted
        # row. This equals native STATE_IN for the current row, not STATE_OUT.
        snapshot(f'decode-input-layer-{layer.index:02d}-recurrent',st.rec[st.cur[li],li])
        snapshot(f'decode-input-layer-{layer.index:02d}-conv',st.conv[li])
        counts['linear_inputs']+=1
    return result


def finish(*args,**kwargs):
    result=originals['finish'](*args,**kwargs)
    if result is not None:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        ordinal=counts['logits'];assert ordinal<OUTPUTS
        snapshot(f'logits-{ordinal:03d}',result);counts['logits']+=1
    return result


forward.finish=finish;forward.gdn_block=gdn;forward.commit=commit;multi.commit=commit
# Observe the unchanged original output and its immediate HC consumer.
output_counts={'projection':0,'consumer':0}
pending_output=None
original_out_proj=forward._out_proj
original_hc_block=forward.hc_block

def output_field(ordinal,name,tensor):
    assert 0<=ordinal<255*48
    round,layer=divmod(ordinal,48)
    if round in (0,254):snapshot(f'output-{round:03d}-layer-{layer:02d}-{name}',tensor)

def out_proj(w,b,x,q,xs,R):
    global pending_output
    if b.prefill:return original_out_proj(w,b,x,q,xs,R)
    ordinal=output_counts['projection']
    assert R==1 and tuple(x.shape)==(1,6144) and tuple(xs.shape)==(1,192)
    assert pending_output is None and output_counts['consumer']==ordinal
    output_field(ordinal,'x',x);output_field(ordinal,'sums',xs)
    mode,got=original_out_proj(w,b,x,q,xs,R)
    assert mode==4 and tuple(got.shape)==(8,1,2560) and got.dtype==torch.float32
    output_field(ordinal,'partials',got)
    pending_output=got.data_ptr();output_counts['projection']+=1
    return mode,got

def hc_block(hc,b,R,eps,streams,low,mode,inject_prev,inject_out,h,branch=None,y=None,wts=None):
    global pending_output
    ordinal=output_counts['consumer']
    if mode==4:
        assert not b.prefill and R==1 and streams==4 and branch.data_ptr()==pending_output
        assert output_counts['projection']==ordinal+1
        output_field(ordinal,'h-in',h[:R]);output_field(ordinal,'inject',inject_prev[:R])
    result=original_hc_block(hc,b,R,eps,streams,low,mode,inject_prev,inject_out,h,branch=branch,y=y,wts=wts)
    if mode==4:
        output_field(ordinal,'h-out',h[:R]);output_field(ordinal,'pss',b.pss[:R])
        output_field(ordinal,'mixed',b.mixed[:R]);output_field(ordinal,'mix-sums',b.xs_mixed[:R])
        pending_output=None;output_counts['consumer']+=1
    return result

forward._out_proj=out_proj;forward.hc_block=hc_block
qsa_counts={'prefill':0,'decode':0}
original_select=forward.attn_mod._launch_select
original_pool=forward.attn_mod.qsa_pool
original_rows=forward.attn_mod.qsa_rows
original_attention=forward.attn_mod.attention
prompt_counts={1:0,2:0,3:0,4:0}
prompt_trace=[]

def trace(stage,pos0,rows,context=None):
    ordinal=prompt_counts[stage]
    piece=ordinal//(12 if stage==1 else 96)
    layer=3+4*(ordinal%12 if stage==1 else (ordinal//8)%12)
    expected=piece*2048+(0 if stage==1 else (ordinal%8)*256)
    position=pos0.item()
    assert piece<64 and rows==(2048 if stage==1 else 256) and position==expected
    if context is None:context=position+rows
    assert context==expected+rows
    prompt_trace.append([stage,piece,layer,position,rows,context]);prompt_counts[stage]+=1

def pool(ikc,pooled,pos0,scale,inv,eps,scratch,rows,*args,**kwargs):
    if rows>1:trace(1,pos0,rows)
    return original_pool(ikc,pooled,pos0,scale,inv,eps,scratch,rows,*args,**kwargs)

def score_rows(iq,pooled,pos0,scratch,rows,*,context=None):
    if rows>1:trace(2,pos0,rows,context)
    return original_rows(iq,pooled,pos0,scratch,rows,context=context)

def attention(q,k,v,pos0,scratch,rows,scale,*args,**kwargs):
    if rows>1:trace(4,pos0,rows,kwargs['context'])
    return original_attention(q,k,v,pos0,scratch,rows,scale,*args,**kwargs)

forward.attn_mod.qsa_pool=pool;forward.attn_mod.qsa_rows=score_rows;forward.attn_mod.attention=attention

def select(scratch,pos0,rows,blocks):
    decode=rows==1
    ordinal=qsa_counts['decode']
    if decode:
        assert ordinal<255*12 and blocks==(131073+ordinal//12+3)//4
    else:
        assert rows==256 and not qsa_counts['decode'] and qsa_counts['prefill']<6144
        trace(3,pos0,rows,blocks*4)
    result=original_select(scratch,pos0,rows,blocks)
    if decode:
        round,ai=divmod(ordinal,12);layer=3+ai*4
        if round in (0,254):
            position=pos0.item();assert position==PROMPT+round
            end=position+1;complete=end//4;count=2048+end%4
            for name,tensor in (('scores',scratch.scores[0,:complete]),('ids',scratch.ids[0,:count]),('count',scratch.nk[:1]),('sparse',scratch.sparse[:1])):
                snapshot(f'qsa-{round:03d}-layer-{layer:02d}-{name}',tensor)
        qsa_counts['decode']+=1
    else:qsa_counts['prefill']+=1
    return result

forward.attn_mod._launch_select=select
try:
    ids=[int(word) for word in (OUT/'prompt.tokens').read_text().split()];assert len(ids)==PROMPT
    result=engine.run(ids,OUTPUTS,1,0,20,.95,1234,False)
    assert counts=={'logits':OUTPUTS,'prefill':1,'decode':1,'linear_inputs':36,'pending_keeps':OUTPUTS-1},counts
    assert qsa_counts=={'prefill':6144,'decode':3060},qsa_counts
    assert prompt_counts=={1:768,2:6144,3:6144,4:6144} and len(prompt_trace)==19200
    (DEST/'prefill-dispatch.json').write_text(json.dumps(prompt_trace,separators=(',',':'))+'\n')
    (DEST/'qsa-dispatch.json').write_text(json.dumps({'prefill_calls':qsa_counts['prefill'],'decode_calls':qsa_counts['decode'],'decode_tile_blocks':8192,'decode_warps':16,'captured_rounds':[0,254],'captured_fields':96,'prefill_pool_calls':768,'prefill_rows_calls':6144,'prefill_attention_calls':6144,'prefill_trace_records':19200,'prefill_pool_policy':'once-per-piece','prefill_context_policy':'window-end'},indent=2)+'\n')
    assert output_counts=={'projection':12240,'consumer':12240} and pending_output is None,output_counts
    (OUT/'output-boundary-capture.json').write_text(json.dumps({'exit_code':0,'counts':output_counts,'observed_decode_rounds':[0,254],'layers':48,'fields_each':9,'timings_usable':False},indent=2)+'\n')
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
    (OUT/'original-capture.json').write_text(json.dumps({'exit_code':0,'counts':counts,
        'prefill_state_frontier':PROMPT,'decode_input_frontier':LAST-1,'decode_cache_frontier':LAST,
        'pending_last_recurrent_row_excluded':False,'timings_usable':False,
        'initial_physical_scratch_parity':initial_scratch_parity,
        'final_physical_scratch_parity':last_table.scratch.parity,
        'request_relative_scratch_parity':last_table.scratch.parity^initial_scratch_parity,
        'bank_bytes_relabelled_only':True,'original_state_reset_for_capture':False},indent=2)+'\n')
finally:
    forward.attn_mod._launch_select=original_select
    forward.attn_mod.qsa_pool=original_pool;forward.attn_mod.qsa_rows=original_rows;forward.attn_mod.attention=original_attention
    forward._out_proj=original_out_proj;forward.hc_block=original_hc_block
    gdn_multi.shared.tree=original_tree
    gdn_multi.keep=original_keep
    for name,function in originals.items():setattr(forward,name,function)
    multi.commit=original_multi_commit
    engine.close()
