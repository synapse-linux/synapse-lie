// SPDX-License-Identifier: MIT
// Actual shared private full-signature projection/boundary entry.
template<int BK,bool RegisterScale>
static bool ScaleRegisterEntry(const void* w,const void* input,const float* conv_w,
    const float* history,float* qkv,float* convolved,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  using namespace lie::qwen_hip::f16_projection;
  lie_qwen_f16_projection_plan p{};
  if(!lie_qualify_ssm_binding_plan(w,input,conv_w,history,qkv,convolved,
                                    n,m,k,channels,taps,&p))return false;
  if constexpr(RegisterScale) {
  hipLaunchKernelGGL((DenseF16SsmScaleRegisterKernel<256,128,BK,8,1>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  } else {
    static_assert(BK==2);
  hipLaunchKernelGGL((DenseF16SsmCompactScaleKernel<256,128,BK,8,1>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  }
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}

#define LIE_SSM_SCALE_ENTRY(name,kblocks,register_scales) \
extern "C" bool name(const void* w,const void* x,const float* cw,const float* h, \
    float* q,float* c,uint32_t n,uint32_t m,uint32_t k,uint32_t nc,uint32_t t,void* s) { \
  return ScaleRegisterEntry<kblocks,register_scales>(w,x,cw,h,q,c,n,m,k,nc,t,s); \
}
LIE_SSM_SCALE_ENTRY(lie_qualify_ssm_scale_register_bk2,2,true)
LIE_SSM_SCALE_ENTRY(lie_qualify_ssm_scale_register_bk4,4,true)
LIE_SSM_SCALE_ENTRY(lie_qualify_ssm_compact_scale_lds,2,false)
#undef LIE_SSM_SCALE_ENTRY
