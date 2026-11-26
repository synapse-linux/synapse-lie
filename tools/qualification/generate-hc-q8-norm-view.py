#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bind qualification to the actual production numerical entries.

Native and candidate algorithms share their production bodies; no private
numerical copy is generated. Frozen historical private probes remain evidence.
"""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
a=p.parse_args();root=Path(__file__).resolve().parents[2];out=a.output.resolve()
out.mkdir(exist_ok=False);kernel=root/'kernels/hip/qwen_flash'
source = '''// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "@K@/hc.hip"
#include "@K@/f16_projection.hip"
#include "@K@/hc_down_f16.hip"
#include "@R@/tools/qualification/hc-q8-norm-view-probe.h"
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
    if (!lie_hip_qwen_hc_q8_norm_view_produce(b,1.0e-6f,stream)) return false;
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
  if (candidate) return lie_hip_qwen_hc_q8_norm_view_mix(b,stream);
  return lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW_Q8,b->span[LIE_HQV_UP_W].data,
    b->span[LIE_HQV_LOW_HALF].data,f(LIE_HQV_NORMAL),nullptr,f(LIE_HQV_MIX),
    b->span[LIE_HQV_MIX_HALF].data,b->span[LIE_HQV_Q8].data,nullptr,b->rows,2560,320,stream);
}
'''.replace('@K@',str(kernel)).replace('@R@',str(root))

(out/'probe.hip').write_text(source)
files=[kernel/n for n in ['hc.hip','hc_combine.hpp','hc_combine_f32_half.inc',
    'hc_f32_inject_ordered.inc',
    'f16_projection.hip','f16_projection_body.inc','hc_down_f16.hip']]
files.append(root/'include/lie/qwen_hc_q8_norm_view.h')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(out/'generation.json').write_text(json.dumps(dict(
 source_sha256={str(f.relative_to(root)):sha(f)for f in files},
 generated_sha256={'probe.hip':sha(out/'probe.hip')},
 production_modified=False,model_selected=False,GPU_used=False,
 production_entries_used=True),indent=2)+'\n')
print(json.dumps(dict(generated=str(out),production_entries_used=True,GPU_used=False)))
