// SPDX-License-Identifier: MIT
// Actual private entry over the unchanged shared C17 borrowed-span validator.
extern "C" bool lie_qualify_hc_moe_wave_scale(
    const lie_hmn_binding *b, bool candidate, void *stream) {
  if (!lie_hmn_plan(b)) return false;
  using namespace lie::qwen_hip::hc;
  const auto f = [&](unsigned i) {
    return static_cast<float *>(b->buffer[i].data);
  };
  const auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(b->rows), dim3(256), 0,
      static_cast<hipStream_t>(stream), f(LIE_HMN_RES),
      static_cast<const __half *>(b->buffer[LIE_HMN_EXPERT].data),
      f(LIE_HMN_WEIGHTS), f(LIE_HMN_SHARED), f(LIE_HMN_GATE), b->gate_stride,
      b->used, f(LIE_HMN_INJECT), b->parts, f(LIE_HMN_GAMMA),
      f(LIE_HMN_SCALES), b->hidden, 1.0e-6f,
      static_cast<__half *>(b->buffer[LIE_HMN_HALF].data),
      f(LIE_HMN_NEXT_W), f(LIE_HMN_NEXT));
  };
  if (candidate) launch(HcMoeHalfWaveScaleKernel);
  else launch(HcMoeHalfRegisterEvenKernel);
  return hipGetLastError() == hipSuccess;
}
