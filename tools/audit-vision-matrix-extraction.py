#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify actual vision matrix callers and unchanged numerical kernel bodies."""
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
 provenance=json.loads((ROOT/'third_party/gufo/vision-matrix-port.json').read_text());ref=ROOT/provenance['reference_root'];recipe=json.loads((ROOT/'adapters/gufo-state/vision-matrix-owned-edits.json').read_text());assert len(recipe['edits'])==1
 edit=recipe['edits'][0];before=(ref/edit['path']).read_text();after=edit['new'];assert before==edit['old'] and h(ref/edit['path'])==provenance['reference_files'][edit['path']]
 for name in ('Round','Patchify','PatchPosition','LayerNorm','BiasResidual','Activate','QkvRope','Softmax','AttentionRows','Finish','ToBf16','Encoder::Open','Encoder::identity','Encoder::ResidentBytes'):
  assert function(before,name)==function(after,name),name
 assert 'std::unique_ptr<gufo::hip::HipblasLtGemm>' not in after and 'lt->RunBf16' not in after
 assert 'lie_matrix_runtime* lt{nullptr};' in after and 'lie_qwen_vision_gemm(lt,w,input,output,rows,out,in,&error)' in after
 assert 'lie_qwen_vision_attention_qk(impl_->lt,k,q+begin*kHeadDim,' in after and 'lie_qwen_vision_attention_pv(impl_->lt,v,probabilities.data,' in after
 assert 'hipblasGemmStridedBatchedEx' not in after and 'hipblasGemmEx' not in after
 assert 'LieCloseMatrix' in after and 'lie_matrix_runtime_close(&lt,&detail)' in after
 assert 'CheckBlas(hipblasSetStream(blas, stream));' in after and 'CheckBlas(hipblasCreate(&blas));' in after
 assert 'std::fprintf(stderr,"vision matrix retirement drain failed\\n");std::abort();' in after
 lt=(ref/'src/models/qwen/hip/kernels/hipblaslt_gemm.hip').read_text();assert h(ref/'src/models/qwen/hip/kernels/hipblaslt_gemm.hip')==provenance['reference_files']['src/models/qwen/hip/kernels/hipblaslt_gemm.hip']
 oracle=(ROOT/'tests/reference/vision_matrix_heuristic_original.inc').read_text()
 for name in ('SelectHipblasLtHeuristicRank','IsUsable','SelectHeuristicAlgorithm'):assert function(lt,name)==function(oracle,name),name
 # Vision always constructed the default options except ignore_environment;
 # no persisted/tuned database or nonzero workspace reaches this source path.
 assert 'HipblasLtGemmOptions{.ignore_environment = true}' in before
 ops_header=(ref/'src/models/qwen/hip/ops/gemm.hpp').read_text()
 assert 'std::string plan_database_path;' in ops_header and 'std::size_t tuning_workspace_bytes{0};' in ops_header
 assert 'database_path.empty() && !options.ignore_environment' in lt
 owner=(ROOT/'src/models/qwen_vision_matrix.c').read_text();bridge=(ROOT/'kernels/hip/qwen_flash/vision_matrix.cpp').read_text()
 assert not any(x in owner for x in ('std::','gufo::','hipblas','hipStream','hipMalloc'))
 assert 'rc!=LIE_UNSUPPORTED' in owner and 'key.variant=LIE_QWEN_VISION_BLAS;key.cached=false;' in owner
 assert 'lie_qwen_vision_algorithm(n,m,k,candidates.data(),count,workspace,&selected,e)' in bridge
 assert 'constexpr size_t workspace=0;' in bridge and 'results.size()' in bridge and 'LIE_QWEN_VISION_ALGORITHMS' in bridge
 assert not any(x in bridge for x in ('std::getenv','TuneBf16','hipblasCreate','hipblasDestroy','hipStreamSynchronize','hipDeviceSynchronize','hipMalloc','workspace_capacity'))
 assert 'hipblasLtCreate' in bridge and 'hipblasLtDestroy' in bridge
 # All upload/weight conversion and scratch allocation/count expressions remain
 # in their original order. Numerical kernel launches are byte-identical.
 for pattern in (r'Allocation\s+\w+\([^;]+;',r'Check\(hipMalloc\([^;]+;',r'\w+<<<[^;]+;'):
  assert re.findall(pattern,before,re.S)==re.findall(pattern,after,re.S),pattern
 previous=json.loads((ROOT/'build/refactor-e-provider-r39-20261016/BUILD-RECEIPT.json').read_text());unchanged={}
 for path,digest in previous['owned_dispatch_files'].items():
  if path.startswith('kernels/hip/'):
   assert h(ROOT/path)==digest,path;unchanged[path]=digest
 report={'passed':True,'original_heuristic_fixture_exact':True,'actual_Encoder_projection_QK_PV_use_C17_matrix':True,'kernel_bodies_launches_upload_conversion_and_scratch_geometry_unchanged':True,'borrowed_BLAS_stream_and_original_workspace_zero_policy':True,'unreached_database_tuning_removed':True,'checked_partial_vendor_retirement':True,'unchanged_HIP_files':unchanged,'encoder_allocation_stream_BLAS_handle_ownership_retired':False,'GPU_execution':False,'performance_assessed':False,'phase_complete':False}
 with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in report.items() if k!='unchanged_HIP_files'}))
if __name__=='__main__':main()
