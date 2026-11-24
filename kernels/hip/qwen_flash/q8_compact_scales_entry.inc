// SPDX-License-Identifier: MIT
// Compile the actual private borrowed-span launch in HIP and CPU recorder modes.
#ifndef LIE_Q8_SCALE_ENTRY
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_compact_scales
#define LIE_Q8_SCALE_ENTRY_LOCAL 1
#endif
#ifndef LIE_Q8_SCALE_KERNEL
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_compact_scales
#define LIE_Q8_SCALE_KERNEL_LOCAL 1
#endif
extern "C" int LIE_Q8_SCALE_ENTRY(
    const lie_q8_compact_scales_binding* b,const lie_qwen_dense_request* request,
    void* queue) {
  lie_qwen_vector_plan p{};
  if(!lie_q8_compact_scales_bind(b,request,&p))return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(LIE_Q8_SCALE_KERNEL,dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(queue),
      static_cast<const block_q8_0*>(b->weights),
      static_cast<const block_q8_1*>(b->input),b->output);
  return hipGetLastError()==hipSuccess?0:-3;
}
#ifdef LIE_Q8_SCALE_ENTRY_LOCAL
#undef LIE_Q8_SCALE_ENTRY
#undef LIE_Q8_SCALE_ENTRY_LOCAL
#endif
#ifdef LIE_Q8_SCALE_KERNEL_LOCAL
#undef LIE_Q8_SCALE_KERNEL
#undef LIE_Q8_SCALE_KERNEL_LOCAL
#endif
