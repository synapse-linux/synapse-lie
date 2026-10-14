# SPDX-License-Identifier: MIT
"""Capture unchanged original HC packing on the fixed checkpoint; no model forward."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('source-root','model','output'):p.add_argument('--'+key,type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
sys.path.insert(0,str(a.source_root/'third_party/tensorfold-v061-path/src'))
import torch
from tensorfold.families.qwen4_exp.cuda import qmm
from tensorfold.families.qwen4_exp.cuda.reader import _Reader
from tensorfold.families.qwen4_exp.cuda.weight_types import Config

cfg=Config.read(a.model);rd=_Reader(a.model,'cuda');manifest={};matrices=[]
record={'scope':'Original unchanged HC tiled/fragment packing only; no model forward, quality or performance acceptance',
        'source_root':str(a.source_root),'model':str(a.model),'layers':cfg.layers,'hidden':cfg.hidden,
        'streams':cfg.streams,'low':cfg.low,'ple_layers':cfg.ple_layers,'matrices':matrices,'files':manifest,
        'exit_code':125,'errors':[]}

def save():(a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
def triple(stem):
    words=rd.get(stem+'.weight')
    return words.view(torch.int32),rd.get(stem+'.scales'),rd.get(stem+'.biases')
def capture(ordinal,side,parts):
    for layout in ('tiled','frag'):
        packed=qmm.stack_q4(parts,layout)
        prefix=f'hc-{ordinal:03d}-{side}-{layout}'
        matrices.append({'name':prefix,'n':packed.n,'k':packed.k,'layout':packed.layout,'gs':packed.gs})
        for name,t in (('words',packed.weight),('scales',packed.scales),('biases',packed.biases)):
            data=t.contiguous().view(torch.uint8).cpu().numpy().tobytes();filename=prefix+'-'+name+'.bin'
            (a.output/filename).write_bytes(data)
            manifest[filename]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'shape':list(t.shape),'dtype':str(t.dtype)}
try:
    with torch.no_grad():
        stems=[('language_model.model.hyper_connection_mixer',False)]
        stems.extend((f'language_model.model.layers.{layer}.{kind}_hyper_connection',True)
                     for layer in range(cfg.layers) for kind in ('attn','mlp'))
        for ordinal,(stem,inject) in enumerate(stems):
            parts=[triple(stem+'.input_mix_weight_down')]
            if inject:parts.append(triple(stem+'.block_inject_weight'))
            capture(ordinal,'down',parts);capture(ordinal,'up',[triple(stem+'.input_mix_weight_up')]);save()
        torch.cuda.synchronize()
        record.update(hc_connections=len(stems),matrices_count=len(matrices),files_count=len(manifest),
                      bytes_captured=sum(v['bytes'] for v in manifest.values()),exit_code=0)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:rd.close()
    except BaseException as error:record['errors'].append({'phase':'reader-close','message':str(error)});record['exit_code']=125
    save()
print(json.dumps({k:v for k,v in record.items() if k not in ('files','matrices')}),flush=True)
raise SystemExit(record['exit_code'])
