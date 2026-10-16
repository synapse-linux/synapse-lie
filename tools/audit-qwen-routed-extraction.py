#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit selected routed source, provenance and original launch reference (no GPU)."""
import argparse
import hashlib
import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def function(text, name):
    match = re.search(r'(?:void|bool|std::size_t) '+re.escape(name)+r'\(',text)
    if not match: raise ValueError(name)
    start=match.start();i=text.index('{',start)+1;depth=1
    while depth:
        depth+=(text[i]=='{')-(text[i]=='}');i+=1
    return text[start:i]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    provenance=json.loads((ROOT/'third_party/gufo/qwen-routed-port.json').read_text())
    assert provenance['source_pin']=='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    ref=ROOT/provenance['reference_directory']
    for name,sha in provenance['reference_files'].items():
        assert hashlib.sha256((ref/name).read_bytes()).hexdigest()==sha,name
    s=(ref/'kernels.hip.cpp').read_text();half=(ref/'q2_down_half_storage.inc').read_text()
    scaled=(ref/'q2_scaled_input.inc').read_text();fixed=(ref/'q2_iq2_fixed_bounds.inc').read_text()
    ggml=(ref/'mmq/ggml-common.h').read_text()
    a=s.index('constexpr std::size_t kRoutedTileTokens = 16;');b=s.index('}  // namespace',a)
    pos=ggml.index('GGML_TABLE_BEGIN(uint64_t, ksigns64, 128)')
    signs=ggml[pos:ggml.index('GGML_TABLE_END()',pos)+len('GGML_TABLE_END()')]
    parts={'main':s[a:b],'fixed_bounds':fixed,'half_storage':half[:half.index('template<int BN>')],
           'scaled_pack':scaled[:scaled.index('bool PackQ2ScaledRows')],'signs_source':signs}
    target=(ROOT/'kernels/hip/qwen_flash/routed.hpp').read_text()
    for name,part in parts.items():
        assert hashlib.sha256(part.encode()).hexdigest()==provenance['exact_sections'][name],name
        if name=='main':part=part.replace('#include "q2_iq2_fixed_bounds.inc"',fixed)
        if name=='signs_source':
            part=part.replace('GGML_TABLE_BEGIN(uint64_t, ksigns64, 128)', 'static const __device__ std::uint64_t ksigns64[128] = {').replace('GGML_TABLE_END()','};')
            assert part in (ROOT/'kernels/hip/qwen_flash/iq2_signs.hpp').read_text()
        else:assert part in target,name
    reference=(ROOT/'tests/reference/qwen_routed_launch.hpp').read_text()
    original=[(s,n) for n in ['RoutedCompactRows','RoutedCompact','RoutedGatedIQ2GemmImpl','RoutedQ2GemmImpl','RoutedGatedIQ2Gemm','RoutedGatedIQ2GemmPacked','RoutedQ2Gemm','RoutedQ2GemmPacked','RoutedF16Gemm','RoutedGatedF16Gemm']]
    original += [(s,n) for n in provenance['launcher_helpers'][:4]]
    original += [(scaled,n) for n in ['PackQ2ScaledRows','LaunchRoutedQ2Scaled','RoutedQ2ScaledGemm']]
    original += [(half,n) for n in ['LaunchRoutedQ2HalfStorage','RoutedQ2ScaledHalfGemm']]
    for text,name in original:assert function(text,name) in reference,name
    recipes=json.loads((ROOT/'adapters/gufo-state/routed-owned-edits.json').read_text())
    texts={'kernels.hip.cpp':s,'q2_down_half_storage.inc':half}
    for e in recipes['edits']:
        name=e['path'].rsplit('/',1)[1]
        assert texts[name].count(e['old'])==1,(name,e['old'][:60])
        texts[name]=texts[name].replace(e['old'],e['new'])
    assert 'LaunchRouted' not in texts['kernels.hip.cpp']
    assert '#include "q2_scaled_input.inc"' not in texts['kernels.hip.cpp']
    assert 'mmq/ggml-common.h' not in texts['kernels.hip.cpp']
    assert '__global__' not in texts['q2_down_half_storage.inc']
    for name in ['routed.hpp','routed.hip','iq2_signs.hpp']:
        text=(ROOT/'kernels/hip/qwen_flash'/name).read_text()
        assert 'gufo::' not in text
        assert not any('src/models/' in line for line in text.splitlines() if line.startswith('#include'))
    out={'passed':True,'numerical_sections':5,'original_host_functions':len(original),
         'adapter_edits':len(recipes['edits']),'upstream_runtime_types':False,
         'source_formats':provenance['source_formats'],'gpu_run':False,
         'numerical_parity_assessed':False,'performance_assessed':False}
    with args.output.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
