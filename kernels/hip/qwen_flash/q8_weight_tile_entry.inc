// SPDX-License-Identifier: MIT
// Shared exact entry source for HIP and CPU launch-recording tests.
extern "C" int lie_hip_qwen_q8_weight_tile_pack(
    const lie_qwen_q8_weight_tile_pack_binding *b,
    const lie_qwen_q8_weight_tile_plan *p,void *stream) {
  if (!lie_qwen_q8_weight_tile_pack_bind(b,p)) return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(PackQ8WeightTileKernel,dim3(p->pack_grid),dim3(256),0,
      static_cast<hipStream_t>(stream),static_cast<const block_q8_0*>(b->source),
      static_cast<unsigned char*>(b->mirror),p->blocks);
  return hipGetLastError()==hipSuccess?0:-3;
}
extern "C" int lie_hip_qwen_q8_weight_tile(
    const lie_qwen_q8_weight_tile_binding *b,const lie_qwen_dense_request *r,
    bool ordinary,const lie_qwen_q8_weight_tile_plan *p,void *stream) {
  lie_qwen_vector_plan v{};
  if (!lie_qwen_q8_weight_tile_bind(b,r,ordinary,p,&v)) return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(mul_mat_vec_q8_k_weight_tile,dim3(v.grid_x,v.grid_y),
      dim3(v.threads),0,static_cast<hipStream_t>(stream),
      static_cast<const unsigned char*>(b->mirror),static_cast<const block_q8_1*>(b->input),b->output);
  return hipGetLastError()==hipSuccess?0:-3;
}
