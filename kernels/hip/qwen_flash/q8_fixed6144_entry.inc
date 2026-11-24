// SPDX-License-Identifier: MIT
// Compile the identical borrowed-span entry for HIP and the CPU launch recorder.
extern "C" int lie_hip_qwen_q8_fixed6144(
    const lie_qwen_q8_fixed6144_binding* binding,
    const lie_qwen_dense_request* request, bool ordinary_decode, void* queue) {
  lie_qwen_vector_plan plan{};
  if(!lie_qwen_q8_fixed6144_bind(binding,request,ordinary_decode,&plan))return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(mul_mat_vec_q8_fixed6144<1>,dim3(plan.grid_x,plan.grid_y),
      dim3(plan.threads),0,static_cast<hipStream_t>(queue),binding->weights,
      static_cast<const block_q8_1*>(binding->input),binding->output);
  return hipGetLastError()==hipSuccess?0:-3;
}
