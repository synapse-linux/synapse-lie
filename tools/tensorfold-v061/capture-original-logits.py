# SPDX-License-Identifier: MIT
"""Observe one unchanged original AR logit row at the first divergent sample."""
from pathlib import Path
import argparse
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('adapter-root','source-root','model','output'):
    p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args()
OUT=a.output
sys.path.insert(0,str(a.adapter_root/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(a.adapter_root),str(a.model),262144,5,6,.6,'int8',
                  version='v0.6.1',vision=True,source_root=str(a.source_root))
import torch
from tensorfold.families.qwen4_exp.cuda import forward
original=forward.finish
calls=0


def finish(*args,**kwargs):
    global calls
    ordinal=calls;calls+=1
    result=original(*args,**kwargs)
    if ordinal==20:
        assert result.shape==(1,248320) and result.dtype==torch.bfloat16
        (OUT/'original-logits.bf16').write_bytes(result.detach().view(torch.int16).cpu().numpy().tobytes())
        print(json.dumps({'event':'capture_logits','ordinal':ordinal,'position':84,'vocab':248320}),flush=True)
    return result


forward.finish=finish
try:
    ids=[int(t) for t in (OUT/'prose.tokens').read_text().split()]
    assert len(ids)==64
    result=engine.run(ids,21,1,1,20,.95,1234,False)
    assert calls==21,calls
    (OUT/'original.json').write_text(result+'\n')
    (OUT/'original-header.json').write_text(engine.header+'\n')
finally:
    forward.finish=original
    engine.close()
print(json.dumps({'exit_code':0,'scope':'Original GPU logits diagnostic only; no performance evidence','finish_calls':calls}),flush=True)
