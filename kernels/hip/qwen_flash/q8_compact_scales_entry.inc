// SPDX-License-Identifier: MIT
// Compile the actual private borrowed-span launch in HIP and CPU recorder modes.
extern "C" int lie_qualify_q8_compact_scales(
    const lie_q8_compact_scales_binding* b,const lie_qwen_dense_request* request,
    void* queue) {
  lie_qwen_vector_plan p{};
  if(!lie_q8_compact_scales_bind(b,request,&p))return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(mul_mat_vec_q8_k_compact_scales,dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(queue),
      static_cast<const block_q8_0*>(b->weights),
      static_cast<const block_q8_1*>(b->input),b->output);
  return hipGetLastError()==hipSuccess?0:-3;
}
