// SPDX-License-Identifier: MIT
// Exact private launch entry shared with CPU ABI/error fixtures.
extern "C" bool lie_hip_qwen_f16_ssm_full_tokens(const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     !lie_qwen_f16_ssm_full_tokens_plan_make(n,m,k,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmFullTokensKernel<>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
