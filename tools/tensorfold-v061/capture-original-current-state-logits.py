# SPDX-License-Identifier: MIT
"""Capture the upstream streams=1 serial component, not the recipe's scheduler."""
from pathlib import Path
import argparse
import json
import os
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--prompt-tokens',type=int,default=8192)
p.add_argument('--output-tokens',type=int,default=256)
p.add_argument('--prefill-rows',type=int,default=2048)
p.add_argument('--vision',choices=('on','off'),default='off')
p.add_argument('--temperature',type=float,default=1.0)
p.add_argument('--top-k',type=int,default=20)
p.add_argument('--top-p',type=float,default=.95)
p.add_argument('--seed',type=int,default=1234)
a=p.parse_args()
if not 0<a.prompt_tokens<=262144 or not 1<a.output_tokens<=262144-a.prompt_tokens or not 0<a.prefill_rows<=2048:
    p.error('Capture prompt, output or prefill rows are outside the supported State window')
if not 0<=a.temperature<=2 or not 0<=a.top_k<=248320 or not 0<a.top_p<=1 or not 0<=a.seed<=4294967295:
    p.error('Capture sampling options are outside the supported range')
os.environ['TENSORFOLD_PREFILL_ROWS']=str(a.prefill_rows)
OUT=a.output;DEST=OUT/'original-activations'
PROMPT=a.prompt_tokens;OUTPUTS=a.output_tokens;LAST=PROMPT+OUTPUTS-1
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
# This intentionally selects upstream Engine/serial_decode. The pinned recipe
# uses streams=5/MultiDecoder even for C1 AR, so this is a component control.
engine=PathEngine(str(a.adapter_root),str(a.model),262144,1,0,.6,'int8',
                  version='v0.6.1',vision=a.vision=='on',source_root=str(a.source_root))
if engine.engine.scheduler is not None or engine.engine.e is None:
    engine.close()
    raise RuntimeError('Upstream serial-component executor was not selected')
import torch
from tensorfold.families.qwen4_exp.cuda import decode,forward,multi
originals={name:getattr(forward,name) for name in ('finish','gdn_block','commit')}
original_multi_commit=multi.commit
original_decode_commit=decode.commit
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
        assert not b.prefill and states and counts['decode']==0
        # Serial decode commits the final accepted recurrent row here.
        capture_state(st,'decode');counts['decode']+=1
    return result


def gdn(layer,w,segs,b,rows,*args,**kwargs):
    st=segs[0][0]
    if not b.prefill and st.pos==LAST-1:
        assert rows==1 and len(segs)==1 and getattr(b,'gdn_tables',None) is None
        li=st.lin_index[layer.index]
        # Serial chain reads this committed previous-row State as STATE_IN.
        snapshot(f'decode-input-layer-{layer.index:02d}-recurrent',st.rec[st.cur[li],li])
        snapshot(f'decode-input-layer-{layer.index:02d}-conv',st.conv[li])
        counts['linear_inputs']+=1
    return originals['gdn_block'](layer,w,segs,b,rows,*args,**kwargs)


def finish(*args,**kwargs):
    result=originals['finish'](*args,**kwargs)
    if result is not None:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        ordinal=counts['logits'];assert ordinal<OUTPUTS
        snapshot(f'logits-{ordinal:03d}',result);counts['logits']+=1
    return result


forward.finish=finish;forward.gdn_block=gdn;forward.commit=commit;multi.commit=commit;decode.commit=commit
try:
    ids=[int(word) for word in (OUT/'prompt.tokens').read_text().split()];assert len(ids)==PROMPT
    result=engine.run(ids,OUTPUTS,1,a.temperature,a.top_k,a.top_p,a.seed,False)
    assert counts=={'logits':OUTPUTS,'prefill':1,'decode':1,'linear_inputs':36},counts
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
    (OUT/'original-capture.json').write_text(json.dumps({'exit_code':0,'counts':counts,
        'physical_prompt_tokens':PROMPT,'output_tokens':OUTPUTS,'prefill_rows':a.prefill_rows,
        'vision':a.vision,'sampling':{'temperature':a.temperature,'top_k':a.top_k,
                                     'top_p':a.top_p,'seed':a.seed},
        'prefill_state_frontier':PROMPT,'decode_input_frontier':LAST-1,'decode_cache_frontier':LAST,
        'committed_last_recurrent_row_included':True,'timings_usable':False},indent=2)+'\n')
finally:
    for name,function in originals.items():setattr(forward,name,function)
    multi.commit=original_multi_commit
    decode.commit=original_decode_commit
    engine.close()
