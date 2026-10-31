// SPDX-License-Identifier: MIT
// Shared model enqueue; numerical policy remains in the C17 owner.
#if (defined(LIE_QWEN_SSM_Q8_BUFFER_ENABLED) && LIE_QWEN_SSM_Q8_BUFFER_ENABLED) || \
    (defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
template<bool LdsColour=false,bool FixedGrid=false>
static bool LieSsmQ8BufferEnqueue(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,void *stream,
    const lie_qwen_f16_projection_plan &p) {
  using namespace lie::qwen_hip::f16_projection;
  // All numerical instances retain one complete native argument frame.
#define LIE_SSM_PROJECT(Kernel) \
  hipLaunchKernelGGL((Kernel),dim3(p.grid_x,p.grid_y),dim3(p.threads),0, \
      static_cast<hipStream_t>(stream),w,static_cast<const __half *>(input),qkv, \
      static_cast<size_t>(n),static_cast<size_t>(m),static_cast<size_t>(k), \
      static_cast<const __half *>(nullptr),static_cast<__half *>(nullptr), \
      static_cast<void *>(nullptr),conv_w,convolved,AttentionProjectionOutput{})
#if defined(LIE_QWEN_SSM_GRID4_FIXED_ENABLED) && LIE_QWEN_SSM_GRID4_FIXED_ENABLED
  if constexpr(FixedGrid) {
    LIE_SSM_PROJECT(DenseF16SsmGrid4FixedKernel<>);
  } else
#endif
#if (defined(LIE_QWEN_SSM_LDS_COLOUR_ENABLED) && LIE_QWEN_SSM_LDS_COLOUR_ENABLED) || \
    (defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
  if constexpr(LdsColour) {
    LIE_SSM_PROJECT(DenseF16SsmLdsColourKernel<>);
  } else
#endif
  {
    LIE_SSM_PROJECT(DenseF16SsmQ8AddressKernel<2>);
  }
#undef LIE_SSM_PROJECT
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
#endif

extern "C" bool lie_hip_qwen_f16_ssm_variant(bool tile128,const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
    !lie_qwen_f16_ssm_variant_plan_make(tile128,n,m,k,&p))return false;
#if (defined(LIE_QWEN_SSM_Q8_BUFFER_ENABLED) && LIE_QWEN_SSM_Q8_BUFFER_ENABLED) || \
    (defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
#if defined(LIE_QWEN_SSM_GRID4_FIXED_ENABLED) && LIE_QWEN_SSM_GRID4_FIXED_ENABLED
  if(lie_qwen_ssm_grid4_fixed_plan(true,tile128,w,input,conv_w,history,
      qkv,convolved,n,m,k,channels,taps,&p))
    return LieSsmQ8BufferEnqueue<false,true>(w,input,conv_w,history,qkv,convolved,
                                          n,m,k,channels,stream,p);
#endif
#if (defined(LIE_QWEN_SSM_LDS_COLOUR_ENABLED) && LIE_QWEN_SSM_LDS_COLOUR_ENABLED) || \
    (defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
#if defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC
  static const bool lds_colour=lie_kernel_variant_enabled(
      false,std::getenv("LIE_DIAG_SSM_LDS_COLOUR"));
#else
  constexpr bool lds_colour=true;
#endif
  if(lie_qwen_ssm_lds_layout_plan(lds_colour,tile128,w,input,conv_w,history,
      qkv,convolved,n,m,k,channels,taps,&p))
    return LieSsmQ8BufferEnqueue<true>(w,input,conv_w,history,qkv,convolved,
                                    n,m,k,channels,stream,p);
#endif
#if defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC
  // Private comparison stays OFF when unset/invalid. Normal products have no
  // environment override; target eligibility and shape policy are independent.
  static const bool buffer32=lie_kernel_variant_enabled(
      false,std::getenv("LIE_DIAG_SSM_Q8_BUFFER"));
#else
  constexpr bool buffer32=true;
#endif
  if(lie_qwen_f16_ssm_buffer_select(&p,n,w,buffer32) &&
      lie_ssm_q8_io_aligned(input,conv_w,history,qkv,convolved))
    return LieSsmQ8BufferEnqueue<>(w,input,conv_w,history,qkv,convolved,
                               n,m,k,channels,stream,p);
#endif
  return lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned(w,static_cast<const __half*>(input),conv_w,history,qkv,convolved,n,m,k,channels,taps,static_cast<hipStream_t>(stream),p);
}
