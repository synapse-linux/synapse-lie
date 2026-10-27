// SPDX-License-Identifier: MIT
// Private entry shared by the HIP object and the CPU launch-binding recorder.
// It never selects a model route, allocates, waits or retries a failed enqueue.
extern "C" bool lie_hip_qwen_hc_q8_norm_view_mix_parallel(
    const lie_qwen_hqv_binding* b, void* stream) {
  lie_qwen_f16_projection_plan p{};
  if (!lie_qwen_hqv_valid(b) || !lie_qwen_f16_projection_plan_make(
      LIE_QWEN_F16_HC_MIX_RAW_Q8,b->rows,10240,320,&p)) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  hipLaunchKernelGGL((lie::qwen_hip::f16_projection::HcQ8NormViewParallelKernel<>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      b->span[LIE_QWEN_HQV_UP_W].data,
      static_cast<const __half*>(b->span[LIE_QWEN_HQV_LOW_HALF].data),
      f(LIE_QWEN_HQV_MIX),std::size_t(b->rows),f(LIE_QWEN_HQV_RES),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_MIX_HALF].data),
      b->span[LIE_QWEN_HQV_Q8].data,f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_SCALES));
  return hipGetLastError()==hipSuccess;
}
