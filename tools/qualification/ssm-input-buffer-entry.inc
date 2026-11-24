// SPDX-License-Identifier: MIT
// Both arms preserve native geometry, full argument frame and boundary kernel.
template<bool Candidate>
static bool SsmInputBufferEntry(const void *w,const void *input,const float *conv_w,
    const float *history,float *qkv,float *convolved,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  using namespace lie::qwen_hip::f16_projection;
  lie_qwen_f16_projection_plan p{};
  if (!lie_qualify_ssm_input_buffer_plan(w,input,conv_w,history,qkv,convolved,
                                       n,m,k,channels,taps,&p)) return false;
#define LIE_SSM_INPUT_LAUNCH(kernel) \
  hipLaunchKernelGGL(kernel,dim3(p.grid_x,p.grid_y),dim3(p.threads),0, \
      static_cast<hipStream_t>(stream),w,static_cast<const __half *>(input),qkv, \
      static_cast<size_t>(n),static_cast<size_t>(m),static_cast<size_t>(k), \
      static_cast<const __half *>(nullptr),static_cast<__half *>(nullptr), \
      static_cast<void *>(nullptr),conv_w,convolved,AttentionProjectionOutput{})
  if constexpr (Candidate) {
    LIE_SSM_INPUT_LAUNCH((DenseF16SsmInputBufferKernel<>));
  } else {
    LIE_SSM_INPUT_LAUNCH((DenseF16SsmQ8AddressKernel<2>));
  }
#undef LIE_SSM_INPUT_LAUNCH
  if (hipGetLastError()!=hipSuccess) return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
#define LIE_SSM_INPUT_ENTRY(name,candidate) \
extern "C" bool name(const void *w,const void *x,const float *cw,const float *h, \
    float *q,float *c,uint32_t n,uint32_t m,uint32_t k,uint32_t nc,uint32_t t,void *s) { \
  return SsmInputBufferEntry<candidate>(w,x,cw,h,q,c,n,m,k,nc,t,s); \
}
LIE_SSM_INPUT_ENTRY(lie_qualify_ssm_input_buffer_parent,false)
LIE_SSM_INPUT_ENTRY(lie_qualify_ssm_input_buffer_candidate,true)
#undef LIE_SSM_INPUT_ENTRY
