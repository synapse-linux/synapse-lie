#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Source audit of shared mapped-file ownership, not hardware qualification."""
import argparse,hashlib,json,subprocess
from pathlib import Path
BASE='cc8f9f90'
def original(p):return subprocess.check_output(['git','show',BASE+':'+p],text=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def function(s,sig):
 a=s.index(sig);at=s.index('{',a)+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[a:at]
def body(s,sig):
 f=function(s,sig);return f[f.index('{')+1:-1]
def audit():
 edits={e['path']:e for e in json.loads(Path('adapters/gufo-state/file-mapping-owned-edits.json').read_text())['edits']}
 e=edits['src/core/gguf_reader.cpp'];old,new=e['old'],e['new']
 sig='std::unique_ptr<GgufReader> GgufReader::OpenMemory('
 assert old[old.index(sig):]==new[new.index(sig):],'memory parser/getters changed'
 expected=body(old,'std::unique_ptr<GgufReader> GgufReader::OpenSplitFileSet(')
 expected=expected.replace('first->','this->').replace('return nullptr;','return false;')
 expected=expected.replace('''  std::vector<std::unique_ptr<GgufReader>> shards(split_count);
  shards[*split_no] = std::move(first);''','''  // Pin the first shard before any allocation/parse of the remaining shards.
  lie_first_.reset(new GgufReader());
  lie_first_->LieTake(*this);
  shards_.resize(split_count);
  shards_[*split_no]=std::move(lie_first_);
  auto& shards=shards_;''')
 expected=expected.replace('''    shards[i] = OpenSingleFile(shard_path, error_msg);
    if (!shards[i]) {''','''    shards[i].reset(new GgufReader());
    if(!shards[i]->LieReadSingleFile(shard_path,error_msg)) {''')
 expected=expected.replace('  auto combined = std::unique_ptr<GgufReader>(new GgufReader());','  auto* combined=this;')
 expected=expected.replace('  combined->shards_ = std::move(shards);\n  return combined;','  return true;')
 assert expected==body(new,'bool GgufReader::LieReadSplitFileSet('),'split validation/combination changed'
 parse=body(old,'std::unique_ptr<GgufReader> GgufReader::OpenSingleFile(')
 parse=parse[parse.index('  try {'):].replace('reader->','this->').replace('return nullptr;','return false;').replace('  return reader;','  return true;')
 current=body(new,'bool GgufReader::LieReadSingleFile(')
 assert current[current.index('  try {'):]==parse,'single-file parse changed'
 e=edits['src/models/qwen38_flash_next/engine.cpp'];current=e['new']
 for sig in ['Model::Model()','bool Model::LieLoad(']:current=current.replace(function(current,sig),function(e['old'],sig),1)
 assert current==e['old'],'Qwen forward/control changed'
 e=edits['src/models/qwen/vision/encoder.hip']
 current=e['new'].replace('    if(reader&&!reader->LieClose(error))return false;\n    reader.reset();\n','',1)
 assert current==e['old'],'vision numerical/allocation code changed'
 p='src/models/glm53/session_open.c';old=original(p);current=Path(p).read_text()
 current=current.replace(function(current,'lie_status lie_glm53_session_close('),function(old,'lie_status lie_glm53_session_close('),1)
 assert current==old,'GLM session open/numerical code changed'
 p='src/models/glm53/executor.c';old=original(p);current=Path(p).read_text().replace('    lie_gguf_catalog *admission_catalog;\n','',1)
 for sig in ['lie_status lie_backend_open(','lie_status lie_backend_open_mtp(','lie_status lie_model_close(']:
  current=current.replace(function(current,sig),function(old,sig),1)
 assert current==old,'GLM executor hot/dispatch code changed'
 p='src/models/glm53.c';old=original(p);current=Path(p).read_text();a=current.index('lie_status lie_glm53_model_close_checked(');b=current.index('const lie_glm53_info *lie_glm53_model_info(',a)
 current=current[:a]+function(old,'void lie_glm53_model_close(')+'\n'+current[b:]
 assert current==old,'GLM metadata binder changed'
 old=original('src/gguf.c');current=Path('src/gguf.c').read_text()
 # Both catalog decoders retain their byte-order/metadata/tensor rules.
 for sig in ['static const unsigned char *take(','static lie_status parse(','static int same_stat(']:
  assert function(old,sig)==function(current,sig),sig
 suffix='struct lie_gguf_file {'
 assert old[old.index(suffix):]==current[current.index(suffix):],'secondary file parser/storage changed'
 protected={}
 for prefix in ['kernels/hip','src/models/glm53']:
  for p in subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,prefix],text=True).splitlines():
   if p in ['src/models/glm53/session_open.c','src/models/glm53/executor.c']:continue
   assert Path(p).read_bytes()==subprocess.check_output(['git','show',BASE+':'+p]),p
   protected[p]=sha(p)
 return {'passed':True,'baseline':BASE,'Qwen_memory_parse_getters_and_weight_geometry_byte_identical':True,'Qwen_single_parse_body_and_split_validation_equal_after_owner_substitution':True,'Qwen_forward_and_control_byte_identical':True,'vision_numerical_and_allocation_body_byte_identical':True,'GLM_metadata_binder_session_open_and_executor_hot_dispatch_byte_identical':True,'C17_catalog_parse_and_secondary_GGUF_file_implementation_byte_identical':True,'unchanged_HIP_and_GLM_files':protected,'GPU_execution':False,'performance_assessed':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=audit();a.output.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({'passed':True,'protected_files':len(d['unchanged_HIP_and_GLM_files'])}))
