// SPDX-License-Identifier: MIT
// Share the normal C17 shape/span/alias owner and complete native argument ABI.
extern "C" bool lie_qualify_ssm_grid4_fixed(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  lie_qwen_f16_projection_plan p{};
  if(!lie_qwen_ssm_lds_layout_plan(true,false,w,input,conv_w,history,qkv,
          convolved,n,m,k,channels,taps,&p))return false;
  if(p.grid_x!=16 || p.grid_y!=64 || p.threads!=256)return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmGrid4FixedKernel<>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(input),qkv,static_cast<size_t>(n),
      static_cast<size_t>(m),static_cast<size_t>(k),static_cast<const __half *>(nullptr),
      static_cast<__half *>(nullptr),static_cast<void *>(nullptr),conv_w,
      convolved,AttentionProjectionOutput{});
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
