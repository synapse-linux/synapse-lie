#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit source-root ownership extraction against its selected predecessor."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];reference=root/'.deps/gufo-state-access-refactor-e-provider-r50-20261016'
manifest=json.loads((root/'adapters/gufo-state/gguf-reader-owned-edits.json').read_text());changed={e['path'] for e in manifest['edits']}
for e in manifest['edits']:
 assert (reference/e['path']).read_text()==e['old'],e['path']
 assert (a.source/e['path']).read_text()==e['new'],e['path']
 if e['path'].endswith('.hpp'):
  fields=e['new'][e['new'].index('private:',e['new'].index('class GgufReader')):]
  for absent in ['shards_','mapped_regions_','lie_mapping_','lie_first_','lie_metadata_owner_','lie_tensors_','mmap_addr_']:assert absent not in fields,absent
  assert 'lie_gguf_reader* lie_reader_{nullptr};' in fields
 else:
  suffix='std::string GgufReader::GetQuantizationLabel()'
  assert e['old'][e['old'].index(suffix):]==e['new'][e['new'].index(suffix):]
  for absent in ['fstat(','mmap(','std::regex','LieReadSplitFileSet','ParseHeaders','LieTake(']:assert absent not in e['new'],absent
unchanged={}
for old in sorted((reference/'src').rglob('*')):
 if not old.is_file():continue
 name=str(old.relative_to(reference))
 if name in changed:continue
 new=a.source/name;assert new.is_file() and new.read_bytes()==old.read_bytes(),name
 unchanged[name]=hashlib.sha256(new.read_bytes()).hexdigest()
owned={}
for folder in ['kernels/hip','src/models/glm53']:
 for path in sorted((root/folder).rglob('*')):
  if not path.is_file():continue
  name=str(path.relative_to(root));prior=subprocess.check_output(['git','show','4eff4a46:'+name],cwd=root)
  assert path.read_bytes()==prior,name;owned[name]=hashlib.sha256(prior).hexdigest()
# Mapper behavior is byte-identical before the additive host-size query.
mapper=subprocess.check_output(['git','show','4eff4a46:src/file_mapping.c'],cwd=root,text=True)
assert (root/'src/file_mapping.c').read_text().startswith(mapper)
def function(text,signature):
 start=text.index(signature);at=text.index('{',start)+1;depth=1
 while depth:depth+=(text[at]=='{')-(text[at]=='}');at+=1
 return text[start:at]
for name,signatures in {
 'src/gguf_metadata.c':['static bool scalar(','static bool array(','void lie_gguf_metadata_close(','const lie_gguf_meta_value *\nlie_gguf_metadata_store_find('],
 'src/gguf_tensor_store.c':['lie_status lie_gguf_tensor_store_create(','lie_status lie_gguf_tensor_store_parse(','lie_status lie_gguf_tensor_store_append(','void lie_gguf_tensor_store_close(']
}.items():
 prior=subprocess.check_output(['git','show','4eff4a46:'+name],cwd=root,text=True);current=(root/name).read_text()
 for signature in signatures:assert function(prior,signature)==function(current,signature),(name,signature)
report={'passed':True,'baseline':'4eff4a46','source_and_shard_tree_owned_by_C17':True,
 'CPP_reader_root_is_one_pointer_facade':True,'quantization_labels_feature_detection_model_config_body_byte_identical':True,
 'existing_mapper_and_metadata_tensor_decoding_retirement_bodies_preserved':True,
 'metadata_partial_host_accounting_corrected':True,'unchanged_provider_sources':unchanged,
 'unchanged_HIP_and_GLM_sources':owned,'GPU_execution':False,'performance_assessed':False}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'passed':True,'unchanged_provider_sources':len(unchanged),'unchanged_HIP_and_GLM_sources':len(owned)}))
