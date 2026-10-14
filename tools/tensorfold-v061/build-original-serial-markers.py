#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build-only original tokenizer/template marker data. No model/weights/GPU run."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--vocabulary',type=int,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--openers-output',type=Path,help='Optional bounded ASCII physical IDs for --marker-openers')
p.add_argument('--assistant-output',type=Path,help='Optional bounded ASCII physical IDs for --marker-assistant')
a=p.parse_args()
for name,expected in (('tokenizers','0.23.1'),('numpy','2.1.0')):
    if importlib.metadata.version(name)!=expected:
        raise ValueError('Original marker extraction requires recorded '+name+' '+expected)
outputs=[path for path in (a.output,a.openers_output,a.assistant_output) if path is not None]
if (not 0<a.vocabulary<=2147483647 or any(path.exists() or path.is_symlink() for path in outputs)
        or len({path.resolve() for path in outputs})!=len(outputs)):
    raise ValueError('Invalid physical vocabulary or occupied output path')
source=a.source.resolve();model=a.model.resolve()
manifest=json.loads((source/'manifest.json').read_text())
if manifest['source_pin']!='17c73e189f5e6a5304cda7ea37f086f9c49b4788' or manifest['recipe_pin']!='4c0dea8ebe93a1d445d6a716b5a38995ff6e9362':
    raise ValueError('Unexpected independently retained original source/recipe')
refs=['src/tensorfold/cuda/markers.py','src/tensorfold/engine/prefill_plan.py',
      'src/tensorfold/cuda/chat_template.py']
hashes={}
for name in refs:
    value=hashlib.sha256((source/name).read_bytes()).hexdigest()
    if value!=manifest['files'][name]:raise ValueError('Original marker reference changed: '+name)
    hashes[name]=value
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
metadata={}
for name in ('config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'):
    path=model/name
    if path.is_file():metadata[name]=hashlib.sha256(path.read_bytes()).hexdigest()
sys.path.insert(0,str(source/'src'))
from tokenizers import Tokenizer
from tensorfold.cuda.markers import TemplateTokens
from tensorfold.engine.prefill_plan import message_markers
from tensorfold.cuda.chat_template import ChatTemplate

openers,assistant=(),();available=False;reason=None
if not (model/'tokenizer.json').is_file():
    reason='Original resume_points: tokenizer.json is absent'
else:
    try:
        tokens=TemplateTokens(Tokenizer.from_file(str(model/'tokenizer.json')),ChatTemplate(model))
        openers,assistant=message_markers(tokens)
        available=bool(openers or assistant)
    except (OSError,ValueError,KeyError) as exc:
        reason=type(exc).__name__+': '+str(exc)
openers=list(map(int,openers));assistant=list(map(int,assistant))
if any(t<0 or t>=a.vocabulary for t in openers+assistant) or len(openers)>a.vocabulary or len(assistant)>2048:
    raise ValueError('Original markers exceed the selected physical vocabulary/plan')
for name,module in list(sys.modules.items()):
    path=getattr(module,'__file__',None)
    if name=='tensorfold' or name.startswith('tensorfold.'):
        if path is None:continue
        location=Path(path).resolve();relative=location.relative_to(source).as_posix()
        if relative not in manifest['files'] or hashlib.sha256(location.read_bytes()).hexdigest()!=manifest['files'][relative]:
            raise ValueError('Imported original module is not the frozen source: '+name)
torch=sys.modules.get('torch')
if torch is not None and torch.cuda.is_initialized():raise ValueError('Marker extraction unexpectedly initialized CUDA')
for name in ('config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'):
    path=model/name
    current=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if current!=metadata.get(name):raise ValueError('Tokenizer/template metadata changed during original extraction: '+name)
versions={name:importlib.metadata.version(name) for name in ('tokenizers','numpy','jinja2')}
result={'schema':1,'source_pin':manifest['source_pin'],'recipe_pin':manifest['recipe_pin'],
        'physical_vocabulary':a.vocabulary,'available':available,'original_fallback_reason':reason,
        'openers':openers,'assistant':assistant,'source_sha256':hashes,'token_metadata_sha256':metadata,
        'sdk_versions':versions,'weights_read':False,'cuda_initialized':False}
result['ascii_artifacts']={}
for name,path,ids in (('openers',a.openers_output,openers),('assistant',a.assistant_output,assistant)):
    if path is None:continue
    if not ids:
        result['ascii_artifacts'][name]={'path':None,'tokens':0,'reason':'Original marker sequence is empty; omit this CLI option'}
        continue
    data=(' '.join(map(str,ids))+'\n').encode('ascii')
    if len(data)>16*1024**2:raise ValueError('Original ASCII marker artifact exceeds the client bound')
    with path.open('xb') as f:f.write(data)
    result['ascii_artifacts'][name]={'path':str(path),'tokens':len(ids),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({'output':str(a.output),'available':available,'openers':len(openers),'assistant':len(assistant),
                  'weights_read':False,'cuda_initialized':False}))
