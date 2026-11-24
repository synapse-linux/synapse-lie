// SPDX-License-Identifier: MIT
// Exact private enqueue code,also exercised by the CPU launch recorder.
extern "C" bool lie_qualify_ssm_current_clock(uint64_t *samples,size_t words,
    uint32_t iterations,void *stream) {
  if(!samples || (uintptr_t)samples%8 || words!=96 || (uintptr_t)samples>UINTPTR_MAX-96u*sizeof(uint64_t) ||
      (iterations!=65536 && iterations!=1048576)) return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL(SsmCurrentClockScaleKernel,dim3(1),dim3(32),0,
      static_cast<hipStream_t>(stream),samples,iterations);
  return hipGetLastError()==hipSuccess;
}
extern "C" bool lie_qualify_ssm_current_stages(const void *w,const void *x,
    const float *cw,const float *h,float *q,float *c,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void *stream,uint64_t *stamps,size_t words) {
  if(m!=16384 || k!=2560 || channels!=10240 || taps!=4) return false;
  const lie_scm_binding binding={w,x,cw,h,q,c,n};
  lie_qwen_f16_projection_plan p{};
  if(!lie_ssm_current_stage_plan(&binding,stamps,words,&p)) return false;
  using namespace lie::qwen_hip::f16_projection;
  if(n==2048) {
  hipLaunchKernelGGL((DenseF16SsmCurrentStagesKernel<true>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(x),q,static_cast<size_t>(n),
      static_cast<size_t>(m),static_cast<size_t>(k),static_cast<const __half *>(nullptr),
      static_cast<__half *>(nullptr),static_cast<void *>(nullptr),cw,c,
      AttentionProjectionOutput{},stamps);
  } else {
  hipLaunchKernelGGL((DenseF16SsmCurrentStagesKernel<false>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(x),q,static_cast<size_t>(n),
      static_cast<size_t>(m),static_cast<size_t>(k),static_cast<const __half *>(nullptr),
      static_cast<__half *>(nullptr),static_cast<void *>(nullptr),cw,c,
      AttentionProjectionOutput{},stamps);
  }
  if(hipGetLastError()!=hipSuccess) return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),q,cw,h,c,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
