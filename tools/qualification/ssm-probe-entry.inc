// SPDX-License-Identifier: MIT
// Shared private borrowed-pointer projection/boundary launch and sticky errors.
#if !defined(LIE_SSM_ENTRY) || !defined(LIE_SSM_KERNEL)
#error "Bind the private SSM entry and numerical kernel explicitly"
#endif
extern "C" bool LIE_SSM_ENTRY(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  lie_qwen_f16_projection_plan p{};
  if(!lie_qualify_ssm_binding_plan(w,input,conv_w,history,qkv,convolved,
      n,m,k,channels,taps,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((LIE_SSM_KERNEL<>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(input),qkv,n,m,k,conv_w,convolved);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
