// SPDX-License-Identifier: MIT
// Shared borrowed-pointer entry for the two matched scheduling instances.
template<bool Relax>
static bool SsmPrefetchFenceEntry(const void *w, const void *input,
    const float *conv_w, const float *history, float *qkv, float *convolved,
    uint32_t n, uint32_t m, uint32_t k, uint32_t channels, uint32_t taps,
    void *stream) {
  lie_qwen_f16_projection_plan p{};
  if (!lie_qualify_ssm_binding_plan(w, input, conv_w, history, qkv, convolved,
        n, m, k, channels, taps, &p)) return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmPrefetchFenceKernel<Relax>),
      dim3(p.grid_x, p.grid_y), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream), w, static_cast<const __half *>(input),
      qkv, n, m, k, conv_w, convolved);
  if (hipGetLastError() != hipSuccess) return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x, p.boundary_grid_y, 3), dim3(256), 0,
      static_cast<hipStream_t>(stream), qkv, conv_w, history, convolved, n,
      channels, m);
  return hipGetLastError() == hipSuccess;
}

#define LIE_SSM_PREFETCH_ENTRY(name,relax) \
extern "C" bool name(const void *w,const void *x,const float *cw,const float *h, \
    float *q,float *c,uint32_t n,uint32_t m,uint32_t k,uint32_t nc,uint32_t t,void *s) { \
  return SsmPrefetchFenceEntry<relax>(w,x,cw,h,q,c,n,m,k,nc,t,s); \
}
LIE_SSM_PREFETCH_ENTRY(lie_qualify_ssm_prefetch_fenced, false)
LIE_SSM_PREFETCH_ENTRY(lie_qualify_ssm_prefetch_unfenced, true)
#undef LIE_SSM_PREFETCH_ENTRY
