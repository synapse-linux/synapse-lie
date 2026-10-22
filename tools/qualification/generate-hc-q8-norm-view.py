#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate a private producer/consumer instance from the actual shared bodies.

No production source is rewritten. Strict anchors refuse source drift. Generated
copies are experiment artifacts; normal native functions remain included as the
exact oracle and must pass code-object/body/metadata equality before GPU use.
"""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('output', type=Path)
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
out = a.output.resolve()
out.mkdir(exist_ok=False)
kernel = root/'kernels/hip/qwen_flash'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)

combine = (kernel/'hc_combine_f32_half.inc').read_text()
combine = replace_once(combine,
    '      *reinterpret_cast<float4*>(out) = n;',
    '      if constexpr (kMaterialize) *reinterpret_cast<float4*>(out) = n;')
anchor = '  }\n\n#pragma unroll\n  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {\n    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;\n    // Every lane'
combine = replace_once(combine, anchor,
    '  }\n  if (threadIdx.x < 4) norm_scales[static_cast<std::size_t>(t)*4+threadIdx.x] = scale[threadIdx.x];\n\n#pragma unroll\n  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {\n    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;\n    // Every lane')
(out/'combine.inc').write_text(combine)
mix = (kernel/'f16_projection_body.inc').read_text()
mix = replace_once(mix,
    '            const float4 v = Load4(xn + token * m + stream * hidden + h);',
    '            const float4 v = NormViewLoad4(xn + token * m + stream * hidden + h,\n'
    '                norm_gamma + stream * hidden + h, norm_scales[token * 4 + stream]);')
(out/'mix.inc').write_text(mix)
source = '''// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Generated private instances. No production selector.
#include "@K@/hc.hip"
#include "@K@/f16_projection.hip"
#include "@K@/hc_down_f16.hip"
#include "@R@/tools/qualification/hc-q8-norm-view-probe.h"
namespace lie::qwen_hip::hc {
template<bool kMaterialize>
__global__ void HcQ8NormViewProducer(float* res,const float* block_out,
    const float* inject,std::uint32_t inject_parts,const float* gamma,float* xn,
    __half* norm_half,std::uint32_t hidden,float eps,const float* next_w,
    float* next_inject,float* norm_scales) {
  constexpr bool kWaveScale=true;
#define LIE_HC_NEXT_INJECT 1
#include "combine.inc"
#undef LIE_HC_NEXT_INJECT
}
}
namespace lie::qwen_hip::f16_projection {
__device__ __forceinline__ float4 NormViewLoad4(const float* r,const float* g,float scale) {
  const float4 value=Load4(r),gamma=Load4(g);
  // Match the selected producer's actual F32 multiply tree; no contraction
  // into the following FMA/half conversion and no precision conversion.
  float4 factor{__fmul_rn(scale,gamma.x),__fmul_rn(scale,gamma.y),
    __fmul_rn(scale,gamma.z),__fmul_rn(scale,gamma.w)};
  // HIP's multiply intrinsic alone does not prevent an enclosing fast-math
  // consumer from reassociating this tree. Keep both original F32 roundings
  // before the mixer FMA, just as the materialized producer anchors its row.
  asm("" : "+v"(factor.x), "+v"(factor.y), "+v"(factor.z), "+v"(factor.w));
  float4 n{__fmul_rn(value.x,factor.x),__fmul_rn(value.y,factor.y),
    __fmul_rn(value.z,factor.z),__fmul_rn(value.w,factor.w)};
  asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
  return n;
}
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcQ8NormViewMix(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_gamma,const float* norm_scales) {
  constexpr std::size_t runtime_m=10240,runtime_k=320;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#include "mix.inc"
#undef LIE_QWEN_SSM_PLANAR
}
}
extern "C" void* lie_qualify_hc_q8_norm_view_function(bool candidate,unsigned stage) {
  using namespace lie::qwen_hip;
  if (stage==0) return candidate ? reinterpret_cast<void*>(hc::HcQ8NormViewProducer<false>)
      : reinterpret_cast<void*>(hc::HcCombineNextInjectKernel);
  if (stage==1) return reinterpret_cast<void*>(hc_down::HcDownSiluHalfKernel<>);
  if (stage==2) return candidate ? reinterpret_cast<void*>(f16_projection::HcQ8NormViewMix<>)
      : reinterpret_cast<void*>(f16_projection::DenseF16GEMMKernel<256,128,1,4,2,8,
          true,false,false,true,true>);
  return nullptr;
}
extern "C" bool lie_qualify_hc_q8_norm_view(const lie_hqv_binding* b,bool candidate,void* stream) {
  if (!lie_hqv_valid(b)) return false;
  using namespace lie::qwen_hip;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  const auto st=static_cast<hipStream_t>(stream);
  auto* half=static_cast<__half*>(b->span[LIE_HQV_NORM_HALF].data);
  if (candidate) {
    hipLaunchKernelGGL((hc::HcQ8NormViewProducer<false>),dim3(b->rows),dim3(256),0,st,
      f(LIE_HQV_RES),f(LIE_HQV_BLOCK),f(LIE_HQV_INJECT),3,f(LIE_HQV_GAMMA),
      f(LIE_HQV_NORMAL),half,2560,1.0e-6f,f(LIE_HQV_NEXT_W),f(LIE_HQV_NEXT),f(LIE_HQV_SCALES));
  } else {
    hipLaunchKernelGGL(hc::HcCombineNextInjectKernel,dim3(b->rows),dim3(256),0,st,
      f(LIE_HQV_RES),f(LIE_HQV_BLOCK),f(LIE_HQV_INJECT),3,f(LIE_HQV_GAMMA),
      f(LIE_HQV_NORMAL),half,2560,1.0e-6f,f(LIE_HQV_NEXT_W),f(LIE_HQV_NEXT));
  }
  if (hipGetLastError()!=hipSuccess) return false;
  const lie_qwen_hc_down_chain_bindings down={b->span[LIE_HQV_DOWN_W].data,half,
    f(LIE_HQV_LOW),b->span[LIE_HQV_LOW_HALF].data,b->span[LIE_HQV_DOWN_W].bytes,
    b->span[LIE_HQV_NORM_HALF].bytes,b->span[LIE_HQV_LOW].bytes,
    b->span[LIE_HQV_LOW_HALF].bytes,b->rows,320,10240,4};
  if (!lie_hip_qwen_hc_down_silu_half(&down,stream)) return false;
  if (candidate) {
    lie_qwen_f16_projection_plan plan{};
    if (!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW_Q8,b->rows,10240,320,&plan)) return false;
    hipLaunchKernelGGL((f16_projection::HcQ8NormViewMix<>),dim3(plan.grid_x,plan.grid_y),
      dim3(plan.threads),0,st,b->span[LIE_HQV_UP_W].data,
      static_cast<const __half*>(b->span[LIE_HQV_LOW_HALF].data),f(LIE_HQV_MIX),
      b->rows,f(LIE_HQV_RES),static_cast<__half*>(b->span[LIE_HQV_MIX_HALF].data),
      b->span[LIE_HQV_Q8].data,f(LIE_HQV_GAMMA),f(LIE_HQV_SCALES));
    return hipGetLastError()==hipSuccess;
  }
  return lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW_Q8,b->span[LIE_HQV_UP_W].data,
    b->span[LIE_HQV_LOW_HALF].data,f(LIE_HQV_NORMAL),nullptr,f(LIE_HQV_MIX),
    b->span[LIE_HQV_MIX_HALF].data,b->span[LIE_HQV_Q8].data,nullptr,b->rows,2560,320,stream);
}
'''.replace('@K@',str(kernel)).replace('@R@',str(root))
(out/'probe.hip').write_text(source)
files=[kernel/n for n in ['hc.hip','hc_combine_f32_half.inc','f16_projection.hip',
    'f16_projection_body.inc','hc_down_f16.hip']]
(out/'generation.json').write_text(json.dumps(dict(
    source_sha256={str(f.relative_to(root)):sha(f)for f in files},
    generated_sha256={n:sha(out/n)for n in ['probe.hip','combine.inc','mix.inc']},
    production_modified=False,model_selected=False,GPU_used=False),indent=2)+'\n')
print(json.dumps(dict(generated=str(out),production_modified=False,GPU_used=False)))
