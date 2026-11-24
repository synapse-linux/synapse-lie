// SPDX-License-Identifier: MIT
// Compile this same enqueue in the HIP probe and the CPU launch recorder.
extern "C" int lie_qualify_q8_generic_cu(const void *weights, const void *input,
    float *output, const lie_qwen_dense_request *r, bool ordinary_decode,
    void *stream) {
  lie_qwen_vector_plan p{};
  if (!weights || !input || !output || !ordinary_decode || !r || r->prefill ||
      r->storage_type != LIE_GGUF_Q8_0 || r->rows != 1 ||
      !lie_qwen_vector_native_plan_make(r->rows, r->m, r->k, false, &p) ||
      p.route != LIE_QWEN_VECTOR_SINGLE ||
      lie_qwen_vector_k_cooperative_eligible(r, ordinary_decode)) return -1;
  lie_qwen_q8_planar_plan mirror{};
  if (lie_qwen_q8_planar_plan_make(r->m, r->k, SIZE_MAX, &mirror) &&
      lie_qwen_q8_planar_vocabulary_eligible(r, &mirror)) return -1;
  using namespace lie::qwen_hip::vector;
  hipLaunchKernelGGL(
      (mul_mat_vec_q8_generic_cu<1, false, 1, false, false, true, 1, false>),
      dim3(p.grid_x, p.grid_y), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream), weights, nullptr,
      static_cast<const block_q8_1 *>(input), output, r->k, r->m,
      p.input_stride, 1u);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
