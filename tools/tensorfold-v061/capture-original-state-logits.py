# SPDX-License-Identifier: MIT
"""Read-only 128K/256-output logits and equivalent original state frontiers."""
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
from tensorfold.families.qwen4_exp.cuda import forward,multi
originals={name:getattr(forward,name) for name in ('finish','gdn_block','commit')}
original_multi_commit=multi.commit
counts={'logits':0,'prefill':0,'decode':0,'linear_inputs':0}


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
        # Multi decode leaves the last accepted recurrent row pending. Its
        # raw state is deliberately excluded from this post-commit witness.
        capture_state(st,'decode');counts['decode']+=1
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
try:
    ids=[int(word) for word in (OUT/'prompt.tokens').read_text().split()];assert len(ids)==PROMPT
    result=engine.run(ids,OUTPUTS,1,0,20,.95,1234,False)
    assert counts=={'logits':OUTPUTS,'prefill':1,'decode':1,'linear_inputs':36},counts
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
    (OUT/'original-capture.json').write_text(json.dumps({'exit_code':0,'counts':counts,
        'prefill_state_frontier':PROMPT,'decode_input_frontier':LAST-1,'decode_cache_frontier':LAST,
        'pending_last_recurrent_row_excluded':True,'timings_usable':False},indent=2)+'\n')
finally:
    for name,function in originals.items():setattr(forward,name,function)
    multi.commit=original_multi_commit
    engine.close()
