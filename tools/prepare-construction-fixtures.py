#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract actual retained-construction host bindings; no numerical bodies."""
import argparse,json
from pathlib import Path

def function(source,signature):
 a=source.index(signature);at=source.index('{',a)+1;depth=1
 while depth:depth+=(source[at]=='{')-(source[at]=='}');at+=1
 return source[a:at]+'\n'
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
root=Path(__file__).resolve().parents[1]
edits=json.loads((root/'adapters/gufo-state/qwen-model-construction-owned-edits.json').read_text())['edits']
engine=next(e['new'] for e in edits if e['path'].endswith('engine.cpp'))
device=json.loads((root/'adapters/gufo-state/qwen-model-device-resource-owned-edits.json').read_text())['edits']
for edit in device:
 if edit['path'].endswith('engine.cpp'):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
executor=json.loads((root/'adapters/gufo-state/qwen-model-executor-resource-owned-edits.json').read_text())['edits']
for edit in executor:
 if edit['path'].endswith('engine.cpp'):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
reader=json.loads((root/'adapters/gufo-state/qwen-model-reader-owned-edits.json').read_text())['edits']
for edit in reader:
 if edit['path'].endswith('engine.cpp'):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
ngram=json.loads((root/'adapters/gufo-state/qwen-model-ngram-resource-owned-edits.json').read_text())['edits']
for edit in ngram:
 if edit['path'].endswith('engine.cpp'):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
parts=[engine[engine.index('static lie_status CloseDeviceModel'):engine.index('Model::Model()')]]
parts.extend(function(engine,s) for s in ['Model::Model()','bool Model::LieClose(',
    'Model::~Model()','bool Model::LieAdoptDevice(',
    'bool Model::LieAdoptExecutor(','bool Model::LieAdoptNgram(','bool Model::LieLoad('])
resource=json.loads((root/'adapters/gufo-state/qwen-session-resource-owned-edits.json').read_text())['edits']
construction=function(engine,'bool Model::LieCreateSession(')
replacement=next(e for e in resource if e['path'].endswith('engine.cpp') and e['old'].startswith('  if(!executor_->LieCreateSession('))
assert construction.count(replacement['old'])==1
parts.append(construction.replace(replacement['old'],replacement['new']))
parts.append(next(e['new'] for e in resource if e['path'].endswith('engine.cpp') and e['old'].startswith('Session::Session(')))
(args.output/'qwen_construction_engine.inc').write_text('// SPDX-License-Identifier: MIT\n'+''.join(parts))
adapter=(root/'adapters/gufo.cpp').read_text()
parts=[function(adapter,s) for s in ['static void set_root_failed(Runtime *runtime,','static lie_status close_runtime_model(void *context,','extern "C" lie_status lie_model_close(','extern "C" lie_status lie_sequence_create(','extern "C" lie_status lie_sequence_close(']]
(args.output/'qwen_construction_adapter.inc').write_text('// SPDX-License-Identifier: MIT\n'+''.join(parts))
a=adapter.index('        std::string message;\n#ifdef LIE_GUFO_CONSTRUCTION_OWNERS')
b=adapter.index('#ifdef LIE_GUFO_QWEN_MATRIX_PLAN',a)
(args.output/'qwen_model_publication.inc').write_text('// SPDX-License-Identifier: MIT\n'+adapter[a:b])
