# SPDX-License-Identifier: MIT
"""Render original qualified HTTP requests into identical physical model inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import sys

p = argparse.ArgumentParser(description=__doc__)
for key in ('source','model','reference','output'):
    p.add_argument('--'+key,type=Path,required=True)
a = p.parse_args()
sys.path.insert(0,str(a.source/'third_party/tensorfold-v061-path/src'))
from tokenizers import Tokenizer
from tensorfold.cuda.chat_template import ChatTemplate
tokenizer = Tokenizer.from_file(str(a.model/'tokenizer.json'))
template = ChatTemplate(a.model)
reference = json.loads(a.reference.read_text())
inputs = a.output/'inputs';inputs.mkdir(exist_ok=False)
manifest = {'scope':'CPU tokenization only, no model forward or GPU', 'inputs':{}, 'workloads':[]}
for name,spec in reference['inputs'].items():
    rendered = template.render([{'role':'user','content':spec['prompt']}],tools=None,
                               enable_thinking=spec['thinking'])
    ids = tokenizer.encode(rendered,add_special_tokens=False).ids
    if len(ids) != spec['prompt_tokens']:
        raise RuntimeError('Original HTTP physical prompt count differs: '+name)
    path = inputs/(name+'.tokens')
    path.write_text(' '.join(map(str,ids))+'\n')
    digest = hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()
    manifest['inputs'][name] = {'path':str(path),'tokens':len(ids),'packed_i32_le_sha256':digest,
                               'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'rendered_sha256':hashlib.sha256(rendered.encode()).hexdigest()}
plan = []
for case in reference['workloads']:
    values = [case['label'],str(inputs/(case['input']+'.tokens')),case['count'],case['clients'],
              case['temperature'],case['seed'],int(case['warmup']),case['idle_ms']]
    plan.append('\t'.join(map(str,values)))
    manifest['workloads'].append({k:v for k,v in case.items() if k != 'expected'})
(a.output/'workload-plan.tsv').write_text('\n'.join(plan)+'\n')
(a.output/'physical-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'physical_inputs':len(manifest['inputs']),'group_trials':len(plan),
                  'requested_streams':sum(case['clients'] for case in reference['workloads']),
                  'maximum_physical_context':max(i['tokens'] for i in manifest['inputs'].values()),
                  'scope':manifest['scope']}),flush=True)
