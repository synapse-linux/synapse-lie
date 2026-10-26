// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_activations.h"
#include "lie/hip_qwen_q8_stage.h"
#include "hc_deferred.hpp"
#if (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) || \
    (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC)
#include "hc_q8_register_even.hpp"
#endif
#if (defined(LIE_QWEN_HC_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_REGISTER_EVEN_ENABLED) || \
    (defined(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
#include "hc_moe_fixed_width.hpp"
#endif
using namespace lie::qwen_hip::hc;
using lie::qwen_hip::hc_mix::HcMixEpilogueF16Kernel;
using lie::qwen_hip::hc_mix::HcMixEpilogueVec4Kernel;

extern "C" bool lie_hip_qwen_hc_mix(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, uint32_t n_tokens,
                   uint32_t hidden, uint32_t streams,
                   void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,0,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_SCALAR,&shape,&plan))return false;
  if(!xn||!gate||!mixed||(inject_w&&!inject))return false;

  hipLaunchKernelGGL(HcMixEpilogueKernel, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams);

  return true;
}

extern "C" bool lie_hip_qwen_hc_mix_vec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       uint32_t n_tokens, uint32_t hidden,
                       uint32_t streams, void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,0,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_VEC4,&shape,&plan))return false;
  if(!xn||!gate||!mixed||(inject_w&&!inject))return false;

  if(plan.route==LIE_QWEN_HC_MIX_SCALAR) {
    hipLaunchKernelGGL(HcMixEpilogueKernel,dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,
        stream,xn,gate,inject_w,mixed,inject,hidden,streams);
    return true;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>,
                     dim3(plan.grid_x,plan.grid_y), dim3(plan.threads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);

  return true;
}

extern "C" bool lie_hip_qwen_hc_mix_f16(const void* xn_buffer, const float* gate,
                          const float* inject_w, float* mixed,
                          void* mixed_half_buffer, void* mixed_q8, float* inject,
                          uint32_t n_tokens, uint32_t hidden,
                          void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* xn=static_cast<const __half*>(xn_buffer);
  auto* mixed_half=static_cast<__half*>(mixed_half_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,4,0,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_F16,&shape,&plan))return false;
  if(!xn||!gate||!mixed||(inject_w&&!inject))return false;

  if (plan.route == LIE_QWEN_HC_MIX_F16) {
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<>),
                       dim3(plan.grid_x,plan.grid_y),
                       dim3(plan.threads), 0, stream, xn, gate, inject_w, mixed,
                       mixed_half, mixed_q8, inject, hidden);
    return true;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<__half>,
                     dim3(plan.grid_x,plan.grid_y), dim3(plan.threads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
  if (mixed_half != nullptr) {
    if(!lie_hip_qwen_narrow(mixed,mixed_half,1,static_cast<std::size_t>(n_tokens)*hidden,stream))return false;
  }
  if (mixed_q8 != nullptr) {
    if(!lie_hip_qwen_quantize_q8_tiled(mixed,mixed_q8,n_tokens,hidden,stream))return false;
  }

  return true;
}

extern "C" bool lie_hip_qwen_hc_combine(float* res, const float* block_out, const float* inject,
               uint32_t inject_parts, const float* gamma, float* xn,
               uint32_t n_tokens, uint32_t hidden,
               uint32_t streams, float eps, void* stream_handle,
               bool decode) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,0,0,0,decode};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F32,&shape,&plan))return false;
  if(!res||!block_out||(inject_parts&&!inject)||(gamma&&!xn))return false;

  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (plan.route == LIE_QWEN_HC_COMBINE_F32_VEC4) {
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(plan.grid_x,plan.grid_y),
                       dim3(plan.threads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps);
    return true;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps);

  return true;
}

static bool launch_combine_f32_half(lie_qwen_hc_operation operation,
    float* res, const float* block_out, const float* inject,
    uint32_t inject_parts, const float* gamma, float* xn, void* norm_half_buffer,
    uint32_t n_tokens, uint32_t hidden, uint32_t streams, float eps,
    void* stream_handle) {
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if (!lie_qwen_hc_plan_make(operation, &shape, &plan)) return false;
  if (!res || !block_out || !inject || !gamma || !xn || !norm_half_buffer)
    return false;
  if ((reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(block_out) |
       reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(xn)) % 16 ||
      reinterpret_cast<uintptr_t>(norm_half_buffer) % 4 ||
      reinterpret_cast<uintptr_t>(inject) % 4) return false;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* norm_half=static_cast<__half*>(norm_half_buffer);
  if (plan.route == LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE) {
    hipLaunchKernelGGL((HcCombineF32HalfKernel<true>),
        dim3(plan.grid_x,plan.grid_y), dim3(plan.threads), 0, stream,
        res, block_out, inject, inject_parts, gamma, xn, norm_half, hidden, eps);
  } else {
    hipLaunchKernelGGL((HcCombineF32HalfKernel<false>),
        dim3(plan.grid_x,plan.grid_y), dim3(plan.threads), 0, stream,
        res, block_out, inject, inject_parts, gamma, xn, norm_half, hidden, eps);
  }
  return true;
}

extern "C" bool lie_hip_qwen_hc_combine_f32_half(float* res,
    const float* block_out, const float* inject, uint32_t inject_parts,
    const float* gamma, float* xn, void* norm_half_buffer, uint32_t n_tokens,
    uint32_t hidden, uint32_t streams, float eps, void* stream_handle) {
#if defined(LIE_HC_WAVE_SCALE_GFX1151) && LIE_HC_WAVE_SCALE_GFX1151
  constexpr auto operation=LIE_QWEN_HC_COMBINE_F32_HALF_AUTO;
#else
  constexpr auto operation=LIE_QWEN_HC_COMBINE_F32_HALF;
#endif
  return launch_combine_f32_half(operation, res, block_out, inject, inject_parts,
      gamma, xn, norm_half_buffer, n_tokens, hidden, streams, eps, stream_handle);
}

extern "C" bool lie_hip_qwen_hc_combine_next_inject(float* res,
    const float* block_out, const float* inject, const float* gamma, float* xn,
    void* norm_half, const float* next_weights, float* next_inject,
    uint32_t rows, uint32_t hidden, uint32_t streams, uint32_t parts,
    float eps, void* stream_handle) {
  const lie_qwen_hc_shape shape{rows,hidden,streams,parts,0,0,0,false};
  lie_qwen_hc_plan p{};
  if (!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_NEXT_INJECT,&shape,&p) ||
      !res || !block_out || !inject || !gamma || !xn || !norm_half ||
      !next_weights || !next_inject) return false;
  if ((reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(block_out) |
       reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(xn) |
       reinterpret_cast<uintptr_t>(next_weights)) % 16 ||
      (reinterpret_cast<uintptr_t>(inject) | reinterpret_cast<uintptr_t>(next_inject) |
       reinterpret_cast<uintptr_t>(norm_half)) % 4) return false;
  hipLaunchKernelGGL(lie::qwen_hip::hc::HcCombineNextInjectKernel,
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream_handle),
      res,block_out,inject,parts,gamma,xn,static_cast<__half*>(norm_half),hidden,eps,
      next_weights,next_inject);
  return true;
}

extern "C" bool lie_hip_qwen_hc_q8_norm_view_produce(
    const lie_qwen_hqv_binding* b,float eps,void* stream) {
  if (!lie_qwen_hqv_valid(b) || !__builtin_isfinite(eps) || eps<=0) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  hipLaunchKernelGGL((lie::qwen_hip::hc::HcQ8NormViewProducer<false>),
      dim3(b->rows),dim3(256),0,static_cast<hipStream_t>(stream),
      f(LIE_QWEN_HQV_RES),f(LIE_QWEN_HQV_BLOCK),f(LIE_QWEN_HQV_INJECT),3,
      f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_NORMAL),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_NORM_HALF].data),2560,eps,
      f(LIE_QWEN_HQV_NEXT_W),f(LIE_QWEN_HQV_NEXT),f(LIE_QWEN_HQV_SCALES));
  return hipGetLastError()==hipSuccess;
}

#if (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED) || \
    (defined(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC)
extern "C" bool lie_hip_qwen_hc_q8_norm_view_register_even_produce(
    const lie_qwen_hqv_binding* b,float eps,void* stream) {
  if (!lie_qwen_hqv_valid(b) || !__builtin_isfinite(eps) || eps<=0) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  hipLaunchKernelGGL(lie::qwen_hip::hc::HcQ8NormViewRegisterEvenProducer,
      dim3(b->rows),dim3(256),0,static_cast<hipStream_t>(stream),
      f(LIE_QWEN_HQV_RES),f(LIE_QWEN_HQV_BLOCK),f(LIE_QWEN_HQV_INJECT),3,
      f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_NORMAL),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_NORM_HALF].data),2560,eps,
      f(LIE_QWEN_HQV_NEXT_W),f(LIE_QWEN_HQV_NEXT),f(LIE_QWEN_HQV_SCALES));
  return hipGetLastError()==hipSuccess;
}
#endif

extern "C" bool lie_hip_qwen_hc_combine_f32_half_native(float* res,
    const float* block_out, const float* inject, uint32_t inject_parts,
    const float* gamma, float* xn, void* norm_half_buffer, uint32_t n_tokens,
    uint32_t hidden, uint32_t streams, float eps, void* stream_handle) {
  return launch_combine_f32_half(LIE_QWEN_HC_COMBINE_F32_HALF,
      res, block_out, inject, inject_parts, gamma, xn, norm_half_buffer,
      n_tokens, hidden, streams, eps, stream_handle);
}

extern "C" bool lie_hip_qwen_hc_combine_f32_half_wave_scale(float* res,
    const float* block_out, const float* inject, uint32_t inject_parts,
    const float* gamma, float* xn, void* norm_half_buffer, uint32_t n_tokens,
    uint32_t hidden, uint32_t streams, float eps, void* stream_handle) {
  return launch_combine_f32_half(LIE_QWEN_HC_COMBINE_F32_HALF_WAVE_SCALE,
      res, block_out, inject, inject_parts, gamma, xn, norm_half_buffer,
      n_tokens, hidden, streams, eps, stream_handle);
}

extern "C" bool lie_hip_qwen_hc_moe_f32(float* res, const float* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     uint32_t gate_stride, uint32_t used,
                     const float* inject, uint32_t inject_parts,
                     const float* gamma, float* xn, uint32_t n_tokens,
                     uint32_t hidden, uint32_t streams, float eps,
                     void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,used,gate_stride,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F32,&shape,&plan))return false;

  if (res == nullptr ||
      expert_out == nullptr || weights == nullptr || shared_out == nullptr ||
      gate == nullptr || inject == nullptr ||
      (gamma != nullptr && xn == nullptr)) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineMoeF32Kernel, dim3(plan.grid_x,plan.grid_y), dim3(plan.threads), 0,
                     stream, res, expert_out, weights, shared_out, gate,
                     gate_stride, used, inject, inject_parts, gamma, xn, hidden,
                     eps);
  return true;
}

extern "C" bool lie_hip_qwen_hc_moe_f32_half(float* res, const float* expert_out,
                         const float* weights, const float* shared_out,
                         const float* gate, uint32_t gate_stride,
                         uint32_t used, const float* inject,
                         uint32_t inject_parts, const float* gamma,
                         float* xn, uint32_t n_tokens,
                         uint32_t hidden, uint32_t streams, float eps,
                         void* stream_handle, void* norm_half_buffer) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* norm_half=static_cast<__half*>(norm_half_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,used,gate_stride,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F32_HALF,&shape,&plan))return false;

  if (gamma == nullptr || norm_half == nullptr)
    return false;
  if (res == nullptr ||
      expert_out == nullptr || weights == nullptr || shared_out == nullptr ||
      gate == nullptr || inject == nullptr ||
      (gamma != nullptr && xn == nullptr)) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineMoeF32HalfKernel, dim3(plan.grid_x,plan.grid_y), dim3(plan.threads),
                     0, stream, res, expert_out, weights, shared_out, gate,
                     gate_stride, used, inject, inject_parts, gamma, xn, hidden,
                     eps, norm_half);
  return true;
}

extern "C" bool lie_hip_qwen_hc_moe_f16(float* res, const void* expert_out_buffer, const float* weights,
                     const float* shared_out, const float* gate,
                     uint32_t gate_stride, uint32_t used,
                     const float* inject, uint32_t inject_parts,
                     const float* gamma, void* xn_buffer, void* xn_q8,
                     uint32_t n_tokens, uint32_t hidden,
                     uint32_t streams, float eps, void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* expert_out=static_cast<const __half*>(expert_out_buffer);
  auto* xn=static_cast<__half*>(xn_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,used,gate_stride,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MOE_F16,&shape,&plan))return false;
  if(!res||(used&&(!expert_out||!weights))||!shared_out||!gate||(inject_parts&&!inject))return false;

  if (gamma == nullptr || xn_q8 == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineMoeF16Kernel, dim3(plan.grid_x,plan.grid_y), dim3(plan.threads), 0,
                     stream, res, expert_out, weights, shared_out, gate,
                     gate_stride, used, inject, inject_parts, gamma, xn, xn_q8,
                     hidden, eps);
  return true;
}

extern "C" bool lie_hip_qwen_hc_combine_f16(float* res, const float* block_out, const float* inject,
                  uint32_t inject_parts, const float* gamma, void* xn_buffer,
                  void* xn_q8, uint32_t n_tokens, uint32_t hidden,
                  uint32_t streams, float eps, void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* xn=static_cast<__half*>(xn_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_COMBINE_F16,&shape,&plan))return false;
  if(!res||!block_out||(inject_parts&&!inject)||(gamma&&!xn))return false;

  // F16 prefill keeps the same reduction even for a one-token tail.
  if (plan.route == LIE_QWEN_HC_COMBINE_F16_VEC4) {
    hipLaunchKernelGGL(HcCombineVec4Kernel<__half>, dim3(plan.grid_x,plan.grid_y),
                       dim3(plan.threads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, eps);
    return true;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps);

  return true;
}

extern "C" bool lie_hip_qwen_hc_deferred_f32(float* res, const float* expert_out,
                              const float* weights, const float* shared_out,
                              const float* gate, uint32_t gate_stride,
                              uint32_t used, const float* inject,
                              uint32_t inject_parts, const float* gamma,
                              float* norm_scales, uint32_t n_tokens,
                              uint32_t hidden, uint32_t streams,
                              float eps, void* stream_handle,
                              void* norm_half_buffer) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* norm_half=static_cast<__half*>(norm_half_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,used,gate_stride,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_DEFERRED_F32,&shape,&plan))return false;

  if (gamma == nullptr || norm_half == nullptr)
    return false;
  if (res == nullptr ||
      expert_out == nullptr || weights == nullptr || shared_out == nullptr ||
      gate == nullptr || inject == nullptr ||
      (gamma != nullptr && norm_scales == nullptr)) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineMoeDeferredNormKernel, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, res, expert_out, weights,
                     shared_out, gate, gate_stride, used, inject, inject_parts,
                     gamma, norm_scales, hidden, eps, norm_half);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_reconstruct(const float* residual, const float* scales,
                       const float* gamma, float* out, uint32_t tokens,
                       void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const lie_qwen_hc_shape shape{tokens,2560,4,0,0,0,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_RECONSTRUCT,&shape,&plan))return false;

  if (tokens == 0 || residual == nullptr || scales == nullptr ||
      gamma == nullptr || out == nullptr)
    return false;
  const std::size_t count = std::size_t(tokens) * 10240;
  hipLaunchKernelGGL(ReconstructHcNormKernel, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, residual, scales, gamma, out,
                     count);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_mix_deferred(const void* up, const void* low_rank_buffer, const float* xn,
                       const float* inject_w, float* mixed, void* mixed_half_buffer,
                       float* inject, uint32_t n_tokens,
                       uint32_t hidden, uint32_t rank,
                       void* stream_handle, const float* norm_scales,
                       const float* norm_gamma) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* low_rank=static_cast<const __half*>(low_rank_buffer);
  auto* mixed_half=static_cast<__half*>(mixed_half_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,4,0,0,0,rank,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&shape,&plan))return false;

  if (norm_scales == nullptr || norm_gamma == nullptr)
    return false;
  if (up == nullptr ||
      low_rank == nullptr || xn == nullptr || mixed == nullptr ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  // Original half weights and reconstructed F32 normalized streams. Interleave
  // gate rows only in the fetch addresses; no persistent weight repacking.
  const dim3 grid(plan.grid_x,plan.grid_y);
  hipLaunchKernelGGL(HcMixDeferredNormKernel, grid, dim3(plan.threads), 0, stream, up,
                     low_rank, mixed, n_tokens, 4 * hidden, rank, xn,
                     mixed_half, nullptr, norm_scales, norm_gamma);
  if (hipGetLastError() != hipSuccess) return false;
  if (inject_w != nullptr) {
    // Keep the original F32 inject products, partials and reduction order.
    // This specialization omits only the gate read and mixed-row output.
    hipLaunchKernelGGL((HcInjectDeferredNormKernel<float, false>),
                       dim3(plan.inject_grid_x,plan.inject_grid_y),
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, inject, hidden, norm_scales, norm_gamma);
  }
  return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_deferred_half(float* res, const void* expert_out_buffer,
                              const float* weights, const float* shared_out,
                              const float* gate, uint32_t gate_stride,
                              uint32_t used, const float* inject,
                              uint32_t inject_parts, const float* gamma,
                              float* norm_scales, uint32_t n_tokens,
                              uint32_t hidden, uint32_t streams,
                              float eps, void* stream_handle,
                              void* norm_half_buffer) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* expert_out=static_cast<const __half*>(expert_out_buffer);
  auto* norm_half=static_cast<__half*>(norm_half_buffer);
  const lie_qwen_hc_shape shape{n_tokens,hidden,streams,inject_parts,used,gate_stride,0,false};
  lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(LIE_QWEN_HC_DEFERRED_HALF,&shape,&plan))return false;

  if (gamma == nullptr || norm_half == nullptr)
    return false;
  if (res == nullptr ||
      expert_out == nullptr || weights == nullptr || shared_out == nullptr ||
      gate == nullptr || inject == nullptr ||
      (gamma != nullptr && norm_scales == nullptr)) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineMoeHalfDeferredNormKernel, dim3(plan.grid_x,plan.grid_y),
                     dim3(plan.threads), 0, stream, res, expert_out, weights,
                     shared_out, gate, gate_stride, used, inject, inject_parts,
                     gamma, norm_scales, hidden, eps, norm_half);
  return hipGetLastError() == hipSuccess;
}

template<class Kernel>
static bool HcMoeNextEnqueue(const lie_qwen_hc_moe_next_binding *b, float eps,
                             void *stream_handle, Kernel kernel) {
  if (!lie_qwen_hc_moe_next_plan(b) || eps != 1.0e-6f) return false;
  const auto f = [&](unsigned i) { return static_cast<float*>(b->buffer[i].data); };
  hipLaunchKernelGGL(kernel, dim3(b->rows), dim3(256), 0,
      static_cast<hipStream_t>(stream_handle),
      f(LIE_QWEN_HMN_RES),
      static_cast<const __half*>(b->buffer[LIE_QWEN_HMN_EXPERT].data),
      f(LIE_QWEN_HMN_WEIGHTS), f(LIE_QWEN_HMN_SHARED), f(LIE_QWEN_HMN_GATE),
      b->gate_stride, b->used, f(LIE_QWEN_HMN_INJECT), b->parts,
      f(LIE_QWEN_HMN_GAMMA), f(LIE_QWEN_HMN_SCALES), b->hidden, eps,
      static_cast<__half*>(b->buffer[LIE_QWEN_HMN_HALF].data),
      f(LIE_QWEN_HMN_NEXT_W), f(LIE_QWEN_HMN_NEXT));
  return true;
}

extern "C" bool lie_hip_qwen_hc_moe_next_inject(
    const lie_qwen_hc_moe_next_binding *b, float eps, void *stream_handle) {
  return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeHalfNextInjectKernel);
}

#if (defined(LIE_QWEN_HC_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_REGISTER_EVEN_ENABLED) || \
    (defined(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
extern "C" bool lie_hip_qwen_hc_moe_register_even(
    const lie_qwen_hc_moe_next_binding *b, float eps, void *stream_handle) {
  if (!lie_qwen_hc_moe_register_even_shape(b)) return false;
  // Refusal precedes enqueue; accepted work retains the owner's HIP checks.
  // R414 preserves the native F32 rounding with fixed hidden2560 indexing.
  return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeHalfFixedWidthKernel);
}
#endif
