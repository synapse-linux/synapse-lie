#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Source identity/host call audit, independent of GPU execution."""
import hashlib,json,re
from pathlib import Path

def call_end(s,start):
    at=s.index('(',start)+1;depth=1
    while depth:
        depth+=(s[at]=='(')-(s[at]==')');at+=1
    return at

def main():
    manifest=json.loads(Path('adapters/gufo-state/vision-kernels-owned-edits.json').read_text())
    assert len(manifest['edits'])==1
    edit=manifest['edits'][0]
    ref=Path('.deps/gufo-state-access-refactor-e-provider-r42-20261016')/edit['path']
    old,new=edit['old'],edit['new'];assert old==ref.read_text()
    port=Path('kernels/hip/qwen_vision/kernels.hpp').read_text()
    start=old.index('__device__ __forceinline__ float Round')
    end=old.index('std::uint16_t ToBf16',start)
    assert old[start:end]==port[port.index('__device__ __forceinline__ float Round'):port.rindex('\n}\n}')+1]
    constants=old[old.index('using Bf16 = hip_bfloat16;'):old.index('void Check(')]
    assert constants in port
    assert len(re.findall(r'__global__ void ',port))==9
    expected=old[:start]+old[end:]
    expected=expected.replace('#include "lie/weight_decode.h"','#include "lie/weight_decode.h"\n#include "lie/hip_vision_kernels.hpp"')
    mapping={'Patchify':'patchify','PatchPosition':'patch_position','LayerNorm':'layer_norm','BiasResidual':'bias_residual','Activate':'activate','QkvRope':'qkv_rope','AttentionRows':'attention_rows','Finish':'finish'}
    sites=[]
    for match in list(re.finditer(r'\b(\w+(?:<\d+>)?)\s*<<<(.*?)>>>',expected,re.S))[::-1]:
        name=match[1];end=call_end(expected,match.end());args=expected[expected.index('(',match.end())+1:end-1]
        sites.append({'kernel':name,'grid':match[2],'arguments':args})
        if name.startswith('Softmax'):continue
        if name=='LayerNorm':
            before,width=args.rsplit(',',1);args=before+', count,'+width
        replacement='lie::vision_kernels::Check(lie_hip_qwen_vision_'+mapping[name]+'('+args+', stream))'
        expected=expected[:match.start()]+replacement+expected[end:]
    assert len(sites)==17
    a=expected.index('      if (count <= 1024)');b=expected.index('      lie_error pv_error{};',a)
    soft=expected[a:b]
    assert re.findall(r'count <= (\d+)',soft)==['1024','2048','4096','8192']
    assert re.findall(r'Softmax<(\d+)>',soft)==['4','8','16','32','0']
    for site in sites:
        if site['kernel'].startswith('Softmax'):
            assert ' '.join(site['grid'].split())=='kHeads * rows, kThreads, 0, stream'
            assert ' '.join(site['arguments'].split())=='scores.As<float>(), probabilities.As<Bf16>(), count'
    expected=expected[:a]+'''      lie::vision_kernels::Check(lie_hip_qwen_vision_softmax(
          scores.As<float>(), probabilities.As<Bf16>(), count, rows, stream));
'''+expected[b:]
    assert expected==new,'unaccounted encoder change'
    assert all(x not in new for x in ['<<<','__global__','__device__'])
    assert new.count('lie::vision_kernels::Check(lie_hip_qwen_vision_')==13
    wrapper=Path('kernels/hip/qwen_vision/launch.hip').read_text()
    for word in ['hipMalloc','hipFree','hipStreamSynchronize','hipGetLastError']:
        assert word not in wrapper
    assert wrapper.count('extern "C" bool lie_hip_qwen_vision_')==9
    oracle=Path('tests/reference/vision_launch_original.inc').read_text()
    assert constants.replace('using Bf16 = hip_bfloat16;\n','') in oracle
    for expr in ['(count * kPatchDim + kThreads - 1) / kThreads','(count * kHidden + kThreads - 1) / kThreads']:
        assert expr in oracle and re.sub(r'\s+','',expr) in re.sub(r'\s+','',old)
    assert re.findall(r'count <= (\d+)',oracle)==re.findall(r'count <= (\d+)',soft)
    flat='(size + kThreads - 1) / kThreads'
    assert flat in oracle
    for site in sites:
        if site['kernel'] in ('BiasResidual','Activate','Finish'):
            args=site['arguments'].rsplit(',',2)
            size=args[-2].strip() if site['kernel']!='Activate' else site['arguments'].rsplit(',',3)[-3].strip()
            original_grid=site['grid'].rsplit(',',3)[0]
            assert re.sub(r'\s+','',flat.replace('size',size))==re.sub(r'\s+','',original_grid)
    assert 'kHeads * rows' in old
    assert 'std::uint64_t{image.width} * image.height > 16777216' in old
    assert 'image.width % 32 != 0' in old and 'image.height % 32 != 0' in old
    print(json.dumps({'passed':True,'preserved_GPU_bodies':10,'owned_kernel_families':9,'original_launch_sites':len(sites),'typed_encoder_calls':13,'complete_encoder_changes_accounted_for':True,'original_geometry_oracle_source_verified':True,'GPU_execution':False,'performance_assessed':False,'encoder_sha256':hashlib.sha256(new.encode()).hexdigest()},indent=2))
if __name__=='__main__':main()
