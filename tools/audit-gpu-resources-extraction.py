#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check C17 resource ownership and preserved numerical bodies; no GPU use."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def h(b):return hashlib.sha256(b).hexdigest()
def function(s,name):
 m=re.search(r'\b'+re.escape(name)+r'\s*\(',s);assert m,name
 at=m.end();depth=1
 while depth:depth+=(s[at]=='(')-(s[at]==')');at+=1
 first=s.index('{',at);at=first+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[first:at]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 prov=json.loads((ROOT/'third_party/gufo/gpu-resources-port.json').read_text());ref=ROOT/prov['reference_root']
 recipe=json.loads((ROOT/'adapters/gufo-state/gpu-resources-owned-edits.json').read_text());texts={};old={}
 for edit in recipe['edits']:
  text=(ref/edit['path']).read_text();assert text==edit['old'] and h(text.encode())==prov['reference_files'][edit['path']]
  texts[Path(edit['path']).name]=edit['new'];old[Path(edit['path']).name]=text
 cpp=texts['executor.cpp'];header=texts['executor.hpp'];weights=texts['device_model.cpp'];batch=texts['batch.cpp']
 for name in ('Executor::Run','Executor::ForwardBody','Executor::MtpBody','Executor::MtpHead','Executor::Forward','Executor::WaitPle','Session::LieCloseGraphs','Session::ConfigureVision','Session::RestoreVisionLayout'):
  assert function(cpp,name)==function(old['executor.cpp'],name),name
 assert not any(s in cpp+batch+weights for s in ('hipMalloc(', 'hipHostMalloc(', 'hipFree(', 'hipHostFree(', 'hipEventDestroy(', 'hipStreamDestroy(', 'lie_matrix_runtime_release_legacy'))
 assert not any(s in header for s in ('std::vector<void*> allocations_', 'std::vector<float*> rollback_allocations_'))
 assert 'RollbackRows rollback_allocations_{};' in header
 for name in ('executor.cpp','batch.cpp'):
  before=old[name];after=texts[name]
  # Every existing typed Alloc call's count/error/counter expression stays
  # byte-identical. The removed generic template is checked separately.
  calls=lambda s: re.findall(r'Alloc<[^>]+>\([^;]+;',s)
  assert calls(before)==calls(after),name
 assert function((ROOT/'tests/reference/gpu_resources_original.inc').read_text(),'Alloc')==function(old['executor.cpp'],'Alloc')
 assert function((ROOT/'tests/reference/gpu_resources_trim_adapter.inc').read_text(),'Session::TrimRollback')==function(cpp,'Session::TrimRollback')
 assert 'WaitPle(error)' in function(cpp,'Executor::LieCloseResources')
 assert 'lie_gpu_execution_resources_close(&resources_,&matrix_,&mmq_scratch_,&detail)' in cpp
 # Original numerical batch bodies differ only in host allocation calls.
 # Verify every non-allocation complete Executor method against its old body.
 same_batch=[]
 for name in re.findall(r'\bExecutor::(\w+)\s*\(',batch):
  symbol='Executor::'+name
  if 'lie::hip_resources::Take' not in function(batch,symbol):
   assert function(batch,symbol)==function(old['batch.cpp'],symbol),symbol;same_batch.append(symbol)
 # Conversion arithmetic and tensor-layout role assignments remain exact.
 for name in ('WidenHalf','NarrowActivations','hipMemcpy2D'):
  calls=lambda s:re.findall(r'\b'+name+r'\([^;]+?\)(?=\s*(?:;|!=))',s,re.S)
  assert calls(weights)==calls(old['device_model.cpp']),name
 assert 'constexpr std::size_t kTailMargin = 4096;' in weights
 for role in ('d.type = t.type;','d.lie_source_type = t.type;','d.cols = static_cast<std::uint32_t>(t.cols);','d.rows = static_cast<std::uint32_t>(t.rows);','d.experts = static_cast<std::uint32_t>(t.experts);','conversions.push_back({ptr, half, count});','conversions.push_back({d.inject.data, wide, count, true});'):
  assert weights.count(role)==old['device_model.cpp'].count(role),role
 assert weights.count('ZeroAsync(')==old['device_model.cpp'].count('hipMemsetAsync(')
 assert 'hipHostGetDevicePointer' in batch and 'LIE_GPU_RESOURCE_MAPPED' in batch
 owner=(ROOT/'src/gpu_resources.c').read_text();compose=(ROOT/'src/gpu_execution_resources.c').read_text()
 assert not any(x in owner+compose for x in ('std::','gufo::','hipMalloc','hipFree','ggml_'))
 assert 'release_legacy' not in compose
 bridge=(ROOT/'kernels/hip/gpu_resources.cpp').read_text()
 for call in ('hipMalloc','hipHostMalloc','hipHostMallocMapped','hipHostMallocDefault','hipStreamCreate','hipEventDisableTiming','hipEventDefault','hipMemsetAsync','hipMemset','hipFree','hipHostFree','hipStreamDestroy','hipEventDestroy','hipStreamSynchronize','hipDeviceSynchronize'):assert call in bridge,call
 previous=json.loads((ROOT/'build/refactor-e-provider-r37-20261016/BUILD-RECEIPT.json').read_text());unchanged={}
 for name,digest in previous['owned_dispatch_files'].items():
  if name.startswith('kernels/hip/'):
   assert h((ROOT/name).read_bytes())==digest,name;unchanged[name]=digest
 report={'passed':True,'exact_original_typed_allocation_fixture':True,'exact_selected_checked_trim_fixture':True,'existing_typed_allocation_expressions_unchanged':True,'forward_graph_vision_calls_unchanged':True,'unchanged_batch_methods':same_batch,'weight_conversion_and_tail_policy_unchanged':True,'actual_Executor_Session_batch_weight_ownership_C17':True,'no_active_legacy_matrix_release_caller':True,'unchanged_HIP_files':unchanged,'GPU_execution':False,'numerical_parity_assessed':False,'performance_assessed':False,'final_model_session_root_retired':False}
 with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='unchanged_HIP_files'}))
if __name__=='__main__':main()
