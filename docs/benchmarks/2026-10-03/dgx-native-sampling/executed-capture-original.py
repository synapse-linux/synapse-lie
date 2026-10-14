# SPDX-License-Identifier: MIT
"""Observe one original target logit row; numerical source and sampler unchanged."""
from pathlib import Path
import json,sys
CAP=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark/capsules/83a3df4992267f92')
OUT=Path(sys.argv[1]);MODEL=Path(sys.argv[2])
sys.path.insert(0,str(CAP/'adapters/tensorfold'))
from lie_tensorfold_path import PathEngine
engine=PathEngine(str(CAP),str(MODEL),262144,5,6,.6,'int8')
from tensorfold.families.qwen4_exp.cuda import multi
original=multi.sample_streams;captured=[]
def sample(logits,starts,positions,samplings):
 for index,ps in enumerate(positions):
  for row,position in enumerate(ps):
   if position==84:
    assert not captured
    raw=logits[starts[index]+row].detach().view(__import__('torch').int16).cpu().numpy().tobytes()
    assert len(raw)==248320*2;(OUT/'original-logits.bf16').write_bytes(raw);captured.append(position)
 return original(logits,starts,positions,samplings)
multi.sample_streams=sample
try:
 ids=[int(x) for x in (OUT/'prose.tokens').read_text().split()]
 result=engine.run(ids,21,1,1,20,.95,1234,False)
 assert captured==[84]
 (OUT/'original.json').write_text(result+'\n')
 (OUT/'original-header.json').write_text(engine.header+'\n')
finally:
 multi.sample_streams=original;engine.close()
print(json.dumps({'capture_position':84,'bytes':248320*2,'exit_code':0}),flush=True)
