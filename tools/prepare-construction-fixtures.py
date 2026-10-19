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
weights=json.loads((root/'adapters/gufo-state/qwen-model-weights-resource-owned-edits.json').read_text())['edits']
for edit in weights:
 if edit['path'].endswith('engine.cpp'):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
vision=json.loads((root/'adapters/gufo-state/qwen-model-vision-resource-owned-edits.json').read_text())['edits']
for edit in vision:
 if edit['path'].endswith('engine.cpp'):
  if edit['old']=='owner->model_->vision_,':
   continue  # Request dispatch is outside the construction fixture.
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
loan=json.loads((root/'adapters/gufo-state/qwen-session-model-loan-owned-edits.json').read_text())['edits']
for edit in loan:
 if edit['path'].endswith('engine.cpp') and (
     edit['old'].startswith('bool Model::LieCreateSession(') or
     edit['old'].startswith('  retained->reset(new Session(')):
  assert engine.count(edit['old'])==1
  engine=engine.replace(edit['old'],edit['new'])
parts=[engine[engine.index('static lie_status CloseDeviceModel'):engine.index('Model::Model()')]]
parts.extend(function(engine,s) for s in ['Model::Model()','bool Model::LieClose(',
    'Model::~Model()','bool Model::LieAdoptDevice(',
    'bool Model::LieAdoptExecutor(','bool Model::LieAdoptNgram(',
    'bool Model::LieAdoptWeights(','bool Model::LieAdoptMtpWeights(',
    'bool Model::LiePrepareVisionSlot(',
    'bool Model::LieLoad('])
resource=json.loads((root/'adapters/gufo-state/qwen-session-resource-owned-edits.json').read_text())['edits']
construction=function(engine,'bool Model::LieCreateSession(')
replacement=next(e for e in resource if e['path'].endswith('engine.cpp') and e['old'].startswith('  if(!executor_->LieCreateSession('))
assert construction.count(replacement['old'])==1
parts.append(construction.replace(replacement['old'],replacement['new']))
session=next(e['new'] for e in resource if e['path'].endswith('engine.cpp') and e['old'].startswith('Session::Session('))
constructor=next(e for e in loan if e['path'].endswith('engine.cpp') and e['old'].startswith('Session::Session('))
assert session.count(constructor['old'])==1
parts.append(session.replace(constructor['old'],constructor['new']))
(args.output/'qwen_construction_engine.inc').write_text('// SPDX-License-Identifier: MIT\n'+''.join(parts))
adapter=(root/'adapters/gufo.cpp').read_text()
parts=[function(adapter,s) for s in ['static lie_status close_selected_model(void *object,','static void destroy_selected_model(void *object,','static lie_status close_selected_session(void *object,','static void destroy_selected_session(void *object,','static void set_root_failed(Runtime *runtime,','static lie_status close_runtime_model(void *context,','extern "C" lie_status lie_model_close(','extern "C" lie_status lie_sequence_create(','extern "C" lie_status lie_sequence_close(']]
(args.output/'qwen_construction_adapter.inc').write_text('// SPDX-License-Identifier: MIT\n'+''.join(parts))
def open_stage_body(name,next_name):
 a=adapter.index(f'      if(phase==LIE_MODEL_OPEN_{name}) {{')
 b=adapter.index(f'      if(phase==LIE_MODEL_OPEN_{next_name}) {{',a)
 body=adapter[a:b].split('\n',1)[1]
 assert body.endswith('        return LIE_OK;\n      }\n')
 return body[:-len('        return LIE_OK;\n      }\n')]
publication=open_stage_body('PUBLISH','CONSTRUCT')+open_stage_body('CONSTRUCT','BIND')
publication=publication.replace('path,*options,','path,options,')
(args.output/'qwen_model_publication.inc').write_text('// SPDX-License-Identifier: MIT\n'+publication)
