#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit reader lifetime refactoring; no GPU or model execution."""
import argparse,hashlib,json,subprocess
from pathlib import Path

def original(path):return subprocess.check_output(['git','show','c9ee4ef5:'+path],text=True)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def function(s,signature):
 a=s.index(signature);at=s.index('{',a)+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[a:at]
def audit():
 old=original('src/row_reader.c');new=Path('src/row_reader.c').read_text()
 unchanged=[]
 for signature in ['static bool cached(','static int read_one(','static void finish(','static request *next_request(','static void *run(','static int compare_jobs(']:
  assert function(old,signature)==function(new,signature),signature
  unchanged.append(signature)
 for signature in ['lie_row_status lie_row_reader_submit(','static lie_row_status collect(','lie_row_status lie_row_reader_cancel(','lie_row_status lie_row_reader_drain(','lie_row_status lie_row_reader_describe(']:
  guarded=function(new,signature).replace('\n    if (r && r->closing)\n        return LIE_ROW_CLOSED;','',1)
  assert function(old,signature)==guarded,signature
 old=original('src/row_stage.c');new=Path('src/row_stage.c').read_text()
 assert old[:old.index('void lie_row_stage_destroy(')]==new[:new.index('lie_row_status lie_row_stage_close(')]
 adapter=Path('adapters/gufo_ngram.hpp').read_text();old=original('adapters/gufo_ngram.hpp')
 for signature in ['void HashNgramRows(','bool NgramTable::Read(','bool NgramTable::WaitRead(','lie_row_status NgramTable::CollectRead(']:
  assert function(old,signature)==function(adapter,signature),signature
  unchanged.append(signature)
 for signature in ['bool NgramTable::StartRead(','lie_row_status NgramTable::BindPrepared(']:
  guarded=function(adapter,signature).replace('lie_closing_ || ','',1)
  assert function(old,signature)==guarded,signature
 edits=json.loads(Path('adapters/gufo-state/reader-retirement-owned-edits.json').read_text())['edits']
 engine=next(e for e in edits if e['path'].endswith('engine.cpp'))
 new=engine['new']
 for signature in ['Model::Model()','bool Model::LieLoad(']:
  new=new.replace(function(new,signature),function(engine['old'],signature),1)
 assert new==engine['old'],'unaccounted engine/forward change'
 protected={}
 for prefix in ['kernels/hip','src/models/glm53']:
  for name in subprocess.check_output(['git','ls-tree','-r','--name-only','c9ee4ef5',prefix],text=True).splitlines():
   assert Path(name).read_bytes()==subprocess.check_output(['git','show','c9ee4ef5:'+name]),name
   protected[name]=sha(name)
 assert Path('src/weight_decode.c').read_text()==original('src/weight_decode.c')
 return {'passed':True,'baseline':'c9ee4ef5','unchanged_reader_numerics_and_dispatch_functions':unchanged,'nonclosing_public_reader_behaviour_equal':True,'stage_policy_before_close_byte_identical':True,'Qwen_engine_except_constructor_and_reader_binding_byte_identical':True,'unchanged_HIP_and_GLM_files':protected,'row_decoder_byte_identical':True,'GPU_execution':False,'performance_assessed':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 d=audit();a.output.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({'passed':True,'protected_files':len(d['unchanged_HIP_and_GLM_files'])}))
