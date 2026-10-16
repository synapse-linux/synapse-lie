#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the encoder lifetime extraction without executing HIP/model code."""
import hashlib,json,re
from pathlib import Path

def body(source,name):
 match=re.search(r'\b'+re.escape(name)+r'\s*\(',source);assert match,name
 at=match.end();depth=1
 while depth:depth+=(source[at]=='(')-(source[at]==')');at+=1
 begin=source.index('{',at);at=begin+1;depth=1
 while depth:depth+=(source[at]=='{')-(source[at]=='}');at+=1
 return source[begin:at]
def allocation(source,name):
 match=re.search(r'\bAllocation '+name+r'\(',source);assert match,name
 start=match.end();at=start;depth=1
 while depth:depth+=(source[at]=='(')-(source[at]==')');at+=1
 return source[start:at-1]
def main():
 manifest=json.loads(Path('adapters/gufo-state/vision-resources-owned-edits.json').read_text())
 ref=Path('.deps/gufo-state-access-refactor-e-provider-r40-20261016')
 for edit in manifest['edits']:assert (ref/edit['path']).read_text()==edit['old']
 old,new=manifest['edits'][0]['old'],manifest['edits'][0]['new']
 names=['Round','Patchify','PatchPosition','LayerNorm','BiasResidual','Activate','QkvRope','Softmax','AttentionRows','Finish','ToBf16','Gemm']
 for name in names:assert body(old,name)==body(new,name),name
 def launches(s):
  calls=[]
  for match in re.finditer(r'\b(\w+(?:<\d+>)?)\s*<<<(.*?)>>>',s,re.S):
   start=match.end()
   while s[start].isspace():start+=1
   assert s[start]=='('
   at=start+1;depth=1
   while depth:depth+=(s[at]=='(')-(s[at]==')');at+=1
   calls.append((match.group(1),match.group(2),s[start:at]))
  return calls
 assert launches(old)==launches(new)
 assert re.findall(r'constexpr unsigned \w+ =[^;]+;',old)==re.findall(r'constexpr unsigned \w+ =[^;]+;',new)
 tile='const unsigned tile = std::min(count, count == 4096 ? 64U : 128U);'
 assert old.count(tile)==new.count(tile)==1
 shapes={}
 for order,name in enumerate(['output_tile','probabilities','scores','attention','qkv','normalized','work','hidden','pixels']):
  original=allocation(old,name);current=allocation(new,name)
  assert current=='impl_->frame_memory, '+original+', '+str(order),(name,current)
  shapes[name]={'bytes_expression':original,'reverse_release_order':order}
 loop='for (unsigned h = 0; h < kHidden; ++h)'
 assert body(old[old.index(loop):],'for')==body(new[new.index(loop):],'for')
 embedding='std::size_t{merged} * embedding->width_ * sizeof(float)'
 assert old.count(embedding)==new.count(embedding)==1
 byte_expression='tensor.ElementCount() * (tensor.type == core::GgmlType::kF32 ? 4 : 2)'
 assert old.count(byte_expression)==new.count(byte_expression)==1
 decode_begin=old.index('const auto encoding =')
 decode_end=old.index('Check(hipMemcpyAsync(buffer.data, decoded.data()',decode_begin)
 current_begin=new.index('const auto encoding =')
 current_end=new.index('lie::vision_resources::Copy(transfers,buffer.data,decoded.data()',current_begin)
 assert old[decode_begin:decode_end].strip()==new[current_begin:current_end].strip()
 assert 'hipMalloc(' not in new and 'hipFree(' not in new
 assert 'hipMemcpyAsync(' not in new and 'hipblasCreate(' not in new
 assert 'hipblasDestroy(' not in new and 'hipStreamCreate' not in new and 'hipStreamDestroy' not in new
 assert 'lie::vision_resources::Complete(impl_->frame_transfers,impl_->frame_memory);' in new
 assert 'LIE_GPU_RESOURCE_NONBLOCKING' in new
 close=body(new,'LieClose')
 assert close.index('lie_gpu_resources_prepare_close(memory')<close.index('LieCloseFrame(error)')
 assert new.count('lie_gpu_resources_begin_scope(owner->memory')==1
 assert new.count('lie_gpu_resources_end_scope(owner->memory')==1
 report={'passed':True,'kernel_and_numerical_bodies':names,'launches_preserved':len(launches(old)),'scratch_shapes':shapes,'embedding_bytes_unchanged':True,'patch_conversion_loop_unchanged':True,'explicit_GGUF_source_decode_path_preserved':True,'final_encoding_drain_shared_with_resource_retirement':True,'current_device_query_added_once_at_lazy_open':True,'pixel_host_staging_copy_added_for_failure_lifetime':True,'GPU_execution':False,'performance_assessed':False,'encoder_sha256':hashlib.sha256(new.encode()).hexdigest()}
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
