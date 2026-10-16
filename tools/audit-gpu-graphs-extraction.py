#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify graph-state ownership and unchanged numerical callers; no GPU run."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def h(data):return hashlib.sha256(data).hexdigest()
def function(s,name):
 m=re.search(r'\b'+re.escape(name)+r'\s*\(',s);assert m,name
 at=m.end();depth=1
 while depth:depth+=(s[at]=='(')-(s[at]==')');at+=1
 first=s.index('{',at);at=first+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[first:at]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 prov=json.loads((ROOT/'third_party/gufo/gpu-graphs-port.json').read_text());recipe=json.loads((ROOT/'adapters/gufo-state/gpu-graphs-owned-edits.json').read_text());ref=ROOT/prov['reference_root'];texts={}
 for edit in recipe['edits']:
  old=(ref/edit['path']).read_text();assert h(old.encode())==prov['reference_files'][edit['path']] and old==edit['old'];texts[Path(edit['path']).name]=edit['new']
 cpp=texts['executor.cpp'];header=texts['executor.hpp'];old=(ref/'src/models/qwen38_flash_next/kernels/rocm/executor.cpp').read_text()
 assert 'std::unordered_map' not in header and 'std::unordered_set' not in header and 'warmed_' not in header
 assert 'lie_gpu_graphs *graphs_{nullptr};' in header and 'LieCloseGraphs' in header
 assert not any(x in cpp for x in ('session.graphs_.','graphs_.begin()','warmed_','hipGraphInstantiate','hipStreamBeginCapture','hipGraphExecDestroy'))
 assert 'lie_gpu_graphs_run(session.graphs_,key,graph,enqueue,&context,synchronize,&error)' in cpp
 assert 'lie_hip_gpu_graphs_open(0,stream_,&s->graphs_' in cpp
 assert 'lie_gpu_graphs_close(&graphs_' in cpp and 'throw std::runtime_error(error)' in cpp
 for name in ('tests/reference/gpu_graphs_original.inc','tests/reference/gpu_graphs_adapter.inc','tests/reference/gpu_graphs_trim_adapter.inc'):
  fixture=(ROOT/name).read_text();selected=old if 'original' in name else cpp
  symbol='Session::TrimRollback' if 'trim_' in name else 'Executor::Run'
  assert function(fixture,symbol)==function(selected,symbol),name
 for name in ('Executor::ForwardBody','Executor::MtpBody','Executor::MtpHead','Executor::Forward','Session::Reset'):
  before=function(old,name);after=function(cpp,name)
  if name=='Executor::Forward':before=before.replace('session.graphs_.contains(key)','GraphPresent(session.graphs_,key)')
  if name=='Session::Reset':before=before.replace('  TrimRollback(0);','  std::string error;\n  if(!TrimRollback(0,&error))throw std::runtime_error(error);')
  assert before==after,name
 # Keep the actual rollback-release body, after checked graph invalidation.
 def tail(s):
  body=function(s,'Session::TrimRollback');return body[body.index('  for (auto row = depth;'):].replace('  return true;\n','')
 assert tail(old)==tail(cpp)
 assert '(key & (std::uint64_t{1} << 32)) != 0' in cpp and '(key & (std::uint64_t{1} << 40)) == 0' in cpp and '(key & 0xFFFFU) > depth + 1' in cpp
 for name in ('Session::ConfigureVision','Session::RestoreVisionLayout'):
  original=function(old,name);selected=function(cpp,name)
  old_invalidation='''    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();'''
  new_invalidation='''    std::string error;
    // DeviceInput completed its original stream drain before publishing the
    // new descriptor. Retain failed handles and refuse the changed session.
    if(!InvalidateGraphs(graphs_,nullptr,nullptr,true,false,&error))
      throw std::runtime_error(error);'''
  assert original.replace(old_invalidation,new_invalidation)==selected,name
 access=(ROOT/'adapters/gufo-state/access.hpp').read_text();assert 'if(!d.TrimRollback(0,&error))return LIE_BACKEND_FAILED;' in access
 # C17 owns policy/state. The backend contains only original HIP calls and
 # failure-only capture observation, no model forward or allocator registry.
 owner=(ROOT/'src/gpu_graphs.c').read_text();assert not any(x in owner for x in ('hipGraph','hipStream','std::','gufo::','ggml_'))
 bridge=(ROOT/'kernels/hip/gpu_graphs.cpp').read_text()
 assert 'hipStreamCaptureModeThreadLocal' in bridge and 'nullptr,nullptr,0)' in bridge
 assert 'hipDeviceSynchronize' not in bridge and 'hipMalloc' not in bridge
 previous=json.loads((ROOT/'build/refactor-e-provider-r36-20261016/BUILD-RECEIPT.json').read_text());unchanged={}
 for name,digest in previous['owned_dispatch_files'].items():
  if name.startswith('kernels/hip/'):
   assert h((ROOT/name).read_bytes())==digest,name;unchanged[name]=digest
 report={'passed':True,'exact_original_and_selected_Run_fixtures':True,'actual_checked_rollback_fixture':True,'numerical_forward_bodies_and_launch_order_unchanged':True,'vision_layout_transfers_unchanged_with_checked_invalidation':True,'rollback_key_predicate_unchanged':True,'C17_graph_state_owner':True,'HIP_backend_default_capture_and_instantiation_flags_unchanged':True,'unchanged_HIP_files':unchanged,'GPU_execution':False,'numerical_parity_assessed':False,'performance_assessed':False,'final_model_session_root_retired':False}
 with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='unchanged_HIP_files'}))
if __name__=='__main__':main()
