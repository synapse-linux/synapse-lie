// SPDX-License-Identifier: MIT
// Borrow existing C17 span/shape checks;native argument frame and boundary.
extern "C" bool lie_qualify_ssm_lds_colour(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  using namespace lie::qwen_hip::f16_projection;
  const lie_scm_binding b={w,input,conv_w,history,qkv,convolved,n};
  lie_qwen_f16_projection_plan p{};
  if (!lie_ssm_q8_source_span(w,LIE_SSM_Q8_BYTES) || !lie_scm_valid(&b) ||
      !lie_qualify_ssm_binding_plan(w,input,conv_w,history,qkv,convolved,
                                    n,m,k,channels,taps,&p)) return false;
  hipLaunchKernelGGL((DenseF16SsmLdsColourKernel<>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(input),qkv,static_cast<size_t>(n),
      static_cast<size_t>(m),static_cast<size_t>(k),static_cast<const __half *>(nullptr),
      static_cast<__half *>(nullptr),static_cast<void *>(nullptr),conv_w,
      convolved,AttentionProjectionOutput{});
  if (hipGetLastError()!=hipSuccess) return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
