#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify canonical integer placement and unchanged vision numerical callers."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def function(s,name):
 m=re.search(r'\b'+re.escape(name)+r'\s*\(',s);assert m,name
 at=m.end();depth=1
 while depth:depth+=(s[at]=='(')-(s[at]==')');at+=1
 first=s.index('{',at);at=first+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[first:at]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 prov=json.loads((ROOT/'third_party/gufo/vision-storage-port.json').read_text());ref=ROOT/prov['reference_root'];recipe=json.loads((ROOT/'adapters/gufo-state/vision-storage-owned-edits.json').read_text());old={};new={}
 for edit in recipe['edits']:
  src=ref/edit['path'];assert h(src)==prov['reference_files'][edit['path']] and src.read_text()==edit['old'];old[Path(edit['path']).name]=edit['old'];new[Path(edit['path']).name]=edit['new']
 for symbol in ('InjectRows','DeviceInput::Inject','DeviceInput::Configure'):
  assert function(old['device_input.hip'],symbol)==function(new['device_input.hip'],symbol),symbol
 for symbol in ('ResizeImage','Prepare','Prompt::IdentityForPrefix'):
  assert function(old['prompt.cpp'],symbol)==function(new['prompt.cpp'],symbol),symbol
 for tag,contents in [('original',old),('selected',new)]:
  fixture=(ROOT/f'tests/reference/vision_layout_{tag}.inc').read_text()
  for symbol in ('RopeLayout::Position','RopeLayout::Delta','RopeLayout::PrefixLength','RopeLayout::Prefix','RopeLayout::Validate'):
   assert function(fixture,symbol)==function(contents['prompt.cpp'],symbol),(tag,symbol)
  fixture=(ROOT/f'tests/reference/vision_storage_{tag}.inc').read_text()
  for symbol in ('DeviceInput::SetRopeScaling','DeviceInput::RestoreLayout','DeviceInput::Configure','DeviceInput::~DeviceInput'):
   assert function(fixture,symbol)==function(contents['device_input.hip'],symbol),(tag,symbol)
 assert 'using ImageGrid=::lie_qwen_image_grid;' in new['prompt.hpp']
 assert not any(x in new['device_input.hip'] for x in ('hipMalloc','hipFree','hipMemcpyAsync','hipStreamSynchronize'))
 assert not any(x in new['device_input.hpp'] for x in ('descriptor_','positions_','capacity_','lie_frequencies_'))
 assert 'lie_qwen_vision_input* storage_{nullptr};' in new['device_input.hpp']
 before=old['executor.cpp'];after=new['executor.cpp'];old_close=function(before,'Session::LieCloseResources');new_close=function(after,'Session::LieCloseResources')
 assert old_close.replace('  return lie::hip_resources::Close(&resources_,error);','  if(!vision_input_.LieCloseStorage(error))return false;\n  return lie::hip_resources::Close(&resources_,error);')==new_close
 assert before.replace(old_close,new_close)==after,'unexpected executor changes'
 owner=(ROOT/'src/models/qwen_vision_input.c').read_text()
 assert 'r->info.pending=true;' in owner and 'r->info.pending=false;' in owner
 assert 'r->descriptor,&r->host,sizeof(r->host)' in owner and 'r->positions,r->staging,bytes' in owner
 assert not any(x in owner for x in ('std::','gufo::','hipMalloc','hipMemcpy','hipStream'))
 bridge=(ROOT/'kernels/hip/qwen_flash/vision_input.cpp').read_text();assert 'hipMemcpyHostToDevice' in bridge and 'hipStreamSynchronize' in bridge
 assert not any(x in bridge for x in ('hipDeviceSynchronize','hipMemcpyDeviceToHost','hipStreamCreate','hipHostMalloc'))
 previous=json.loads((ROOT/'build/refactor-e-provider-r38-20261016/BUILD-RECEIPT.json').read_text());unchanged={}
 for path,digest in previous['owned_dispatch_files'].items():
  if path.startswith('kernels/hip/'):
   assert h(ROOT/path)==digest,path;unchanged[path]=digest
 encoder=ref/'src/models/qwen/vision/encoder.hip';assert not any(x['path'].endswith('encoder.hip') for x in recipe['edits'])
 report={'passed':True,'canonical_grid_layout_oracles_exact':True,'actual_original_selected_storage_methods_exact':True,'InjectRows_Inject_preprocessing_Prepare_unchanged':True,'session_graphs_before_vision_storage_retirement':True,'C17_owns_GPU_and_retained_async_host_sources':True,'HIP_transfer_and_queue_kind_unchanged':True,'unchanged_HIP_files':unchanged,'encoder_reference_sha256':h(encoder),'encoder_ownership_retired':False,'GPU_execution':False,'performance_assessed':False,'phase_complete':False}
 with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='unchanged_HIP_files'}))
if __name__=='__main__':main()
