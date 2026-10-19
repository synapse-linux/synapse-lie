#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the attention/indexer ownership transfer against pinned selected source.

This is a host source/launch-identity audit, never numerical GPU evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def function(text,name):
    match=re.search(r'(?:void|bool) '+re.escape(name)+r'\(',text)
    if not match:raise ValueError('Missing original launcher: '+name)
    start=match.start();body=text.index('{',start);depth=1;end=body+1
    while depth:
        depth+=(text[end]=='{')-(text[end]=='}');end+=1
    return text[start:end]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    provenance=json.loads((ROOT/'third_party/gufo/qwen-attention-port.json').read_text())
    ref=ROOT/provenance['reference_directory']
    assert provenance['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    for name,expected in provenance['reference_files'].items():assert sha(ref/name)==expected,name
    text=(ref/'kernels.hip.cpp').read_text()
    prepare=text[text.index('__global__ void UnpackQGateKernel'):text.index('__global__ void StoreRowsKernel')]
    a=text.index('__global__ void StoreRowsKernel');b=text.index('/// grid: the most blocks a batch can complete.',a)
    store=text[a:b].rstrip()+'\n\n'
    pool=text[b:text.index('// F16 WMMA fragments',b)]
    score=text[text.index('// Keep indexer queries in F32'):text.index('/// grid (heads, queries), block 256')]
    a=score.index('// F16 fragments are used');b=score.index('__global__ void SelectScoreKernel',a)
    fragment=score[a:b];score=score[:a]+score[b:]
    scalar=text[text.index('/// grid (heads, queries), block 256'):text.index('template<unsigned MaxExperts>')]
    a=scalar.index('__global__ void AttentionMergeKernel');b=scalar.index('{',a);depth=1;i=b+1
    while depth:depth+=(scalar[i]=='{')-(scalar[i]=='}');i+=1
    scalar=scalar[:i]+'\n\n'
    wmma=text[text.index('// Masked prefill attention on the WMMA'):text.index('// W8A8 int8 WMMA GEMM over')]
    parts=dict(prepare=prepare,store_rows=store,indexer_pool=pool,indexer_select=score,
               scalar=scalar,wmma_fragment=fragment,wmma=wmma)
    targets={'prepare':'attention_prepare.hpp','store_rows':'indexer.hpp',
             'indexer_pool':'indexer.hpp','indexer_select':'indexer.hpp',
             'scalar':'attention.hpp','wmma_fragment':'attention.hpp','wmma':'attention.hpp'}
    def bind(s):
        return (s.replace('qwen::vision::DeviceRope','lie_qwen_device_rope')
                .replace('qwen::vision::LieRopeFrequency','rope::LieRopeFrequency')
                .replace('qwen::vision::LieRopeScale','rope::LieRopeScale')
                .replace('qwen::vision::RopePosition','rope::RopePosition'))
    for name,part in parts.items():
        assert hashlib.sha256(part.encode()).hexdigest()==provenance['exact_sections'][name],name
        assert bind(part) in (ROOT/'kernels/hip/qwen_flash'/targets[name]).read_text(),name
    # Original functions remain exact in the no-device reference fixture.
    reference=(ROOT/'tests/reference/qwen_attention_launch.hpp').read_text()
    names=['UnpackQGate','PrepareAttention','Rope','StoreKv','StoreRows',
           'PoolIndexerBlocks','SelectBlocks','Attention','WmmaCausalAttention']
    for name in names:
        old=function(text,name).replace('#if LIE_LONG_CONTEXT_WMMA','#if LIE_REFERENCE_LONG_CONTEXT_WMMA')
        assert old in reference,name
    recipe=json.loads((ROOT/'adapters/gufo-state/attention-owned-edits.json').read_text())
    for precise in (False,True):
        selected=text
        if precise:
            f32=json.loads((ROOT/'adapters/gufo-state/qwen-f32-prefill-attention-edits.json').read_text())
            for edit in f32['edits']:
                assert selected.count(edit['old'])==1
                selected=selected.replace(edit['old'],edit['new'])
        for edit in recipe['edits']:
            assert selected.count(edit['old'])==1,edit['old'][:80]
            selected=selected.replace(edit['old'],edit['new'])
        assert ('if (n_tokens > 0) return false;' in selected)==precise
    for name in ['attention_prepare.hip','indexer.hip','attention.hip',*set(targets.values())]:
        owned=(ROOT/'kernels/hip/qwen_flash'/name).read_text()
        assert 'gufo::' not in owned and 'src/models/' not in '\n'.join(line for line in owned.splitlines() if line.startswith('#include'))
    out=dict(passed=True,numerical_sections=len(parts),original_launchers=len(names),
             f32_policy_variants=[False,True],upstream_runtime_types=False,
             allowed_rebindings=provenance['allowed_rebindings'],gpu_run=False,
             numerical_parity_assessed=False,performance_assessed=False)
    with args.output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))

if __name__=='__main__':main()
