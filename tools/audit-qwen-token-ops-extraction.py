#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check token/route/MTP original source and C17 candidate ABI without GPU work."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def function(text,name,prefix=r'(?:void|bool|std::uint32_t) '):
    match=re.search(prefix+re.escape(name)+r'\(',text)
    if not match:raise ValueError(name)
    start=match.start();i=text.index('{',start)+1;depth=1
    while depth:depth+=(text[i]=='{')-(text[i]=='}');i+=1
    return text[start:i]
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    prov=json.loads((ROOT/'third_party/gufo/qwen-token-ops-port.json').read_text())
    assert prov['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    ref=ROOT/prov['reference_directory']
    for name,sha in prov['reference_files'].items():assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==sha,name
    sampling=(ref/'../../mtp_sampling.hpp').read_text();assert 'inline constexpr std::size_t kMtpCandidates = 64;' in sampling
    s=(ref/'kernels.hip.cpp').read_text()
    parts={
      'embedding_norm':s[s.index('__global__ void EmbedKernel'):s.index('/// grid (tokens, hidden chunks')],
      'router_moe':s[s.index('template<unsigned MaxExperts>'):s.index('/// dst[t] = row')],
      'mtp_hidden':s[s.index('__global__ void MtpHiddenKernel'):s.index('__device__ __forceinline__ ArgmaxCandidate')],
      'selection':s[s.index('__device__ __forceinline__ ArgmaxCandidate'):s.index('// copy numerical bodies are owned')],
      'expert_counts':function(s,'ExpertCountsKernel',r'__global__ void ')}
    for name,part in parts.items():
      assert hashlib.sha256(part.encode()).hexdigest()==prov['exact_sections'][name],name
      path='kernels/hip/selection.hpp' if name=='selection' else 'kernels/hip/qwen_flash/'+('router_moe' if name=='expert_counts' else name)+'.hpp'
      assert part in (ROOT/path).read_text(),name
    reference=(ROOT/'tests/reference/qwen_token_ops_launch.hpp').read_text()
    for name in prov['original_launchers']:assert function(s,name) in reference,name
    recipe=json.loads((ROOT/'adapters/gufo-state/token-ops-owned-edits.json').read_text())
    texts={name:(ref/name).read_text() for name in ['kernels.hip.cpp','kernels.hpp','executor.hpp']}
    for e in recipe['edits']:
      name=e['path'].rsplit('/',1)[1];assert texts[name].count(e['old'])==1,(name,e['old'][:80]);texts[name]=texts[name].replace(e['old'],e['new'])
    assert '__global__' not in texts['kernels.hip.cpp']
    assert 'using ArgmaxCandidate=lie_gpu_argmax_candidate;' in texts['kernels.hpp']
    assert 'struct ArgmaxCandidate;' not in texts['executor.hpp']
    assert 'mtp_sampling.hpp' not in texts['kernels.hip.cpp']
    assert 'SelectMtpCandidates' not in texts['kernels.hip.cpp']
    for path in ['kernels/hip/selection.hpp','kernels/hip/selection.hip']+['kernels/hip/qwen_flash/'+n+suffix for n in ['embedding_norm','router_moe','mtp_hidden'] for suffix in ['.hpp','.hip']]:
      text=(ROOT/path).read_text();assert 'gufo::' not in text,path
      assert not any('src/models/' in line for line in text.splitlines() if line.startswith('#include')),path
    assert 'qwen' not in (ROOT/'include/lie/gpu_selection.h').read_text().lower()
    out={'passed':True,'numerical_sections':5,'original_host_functions':len(prov['original_launchers']),
      'adapter_edits':len(recipe['edits']),'candidate_layout_owned':True,'model_neutral_selection_contract':True,
      'old_combined_translation_unit_numerical_definitions':0,'upstream_runtime_types':False,
      'gpu_run':False,'numerical_parity_assessed':False,'performance_assessed':False}
    with args.output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
