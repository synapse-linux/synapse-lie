# SPDX-License-Identifier: MIT
"""Observe computed QSA fields at the final row of a fixed original 128K prompt."""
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
from tensorfold.families.qwen4_exp.cuda import attention
original=attention.qsa_rows
calls=captured=0


def snapshot(layer,field,tensor):
    t=tensor.detach().contiguous()
    if t.dtype==torch.bfloat16:raw=t.view(torch.int16).cpu().numpy().tobytes()
    else:
        assert t.dtype in (torch.float32,torch.int32)
        raw=t.cpu().numpy().tobytes()
    (DEST/f'layer-{layer:02d}-{field}.bin').write_bytes(raw)


def rows(iq,pooled,pos0,scratch,n,*,context=None):
    global calls,captured
    call=calls;calls+=1
    result=original(iq,pooled,pos0,scratch,n,context=context)
    if call//96==63 and call%8==7:
        layer=(call%96)//8
        assert n==256 and int(pos0.item())==130816 and scratch.nb==65538 and layer==captured
        snapshot(layer,'query',iq[255])
        snapshot(layer,'pooled',pooled[:32768])
        snapshot(layer,'scores',scratch.scores[255,:32768])
        count=int(scratch.nk[255].item());assert count==2048
        snapshot(layer,'ids',scratch.ids[255,:count])
        snapshot(layer,'count',scratch.nk[255:256])
        snapshot(layer,'sparse',scratch.sparse[255:256])
        captured+=1
    return result


attention.qsa_rows=rows
try:
    ids=[int(word) for word in (OUT/'prompt.tokens').read_text().split()];assert len(ids)==131072
    result=engine.run(ids,1,1,0,20,.95,1234,False)
    assert calls==6144 and captured==12,(calls,captured)
    (OUT/'original.json').write_text(result+'\n');(OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    attention.qsa_rows=original
    engine.close()
print(json.dumps({'exit_code':0,'scope':'Read-only final-row QSA fields at 128K, unchanged original GPU numerical functions; no timing evidence','calls':calls,'layers':captured,'logical_context':262144,'allocated_cache_positions':262151,'score_stride':65538}),flush=True)
