// SPDX-License-Identifier: MIT
// The exact enqueue body is compiled in HIP and CPU launch-recorder tests.
extern "C" int lie_qualify_q8_subwave_pairs(
    const lie_q8_subwave_pairs_binding *b, const lie_qwen_dense_request *request,
    bool ordinary_decode, void *stream) {
    lie_q8_subwave_pairs_plan p{};
    if (!lie_q8_subwave_pairs_bind(b, request, ordinary_decode, &p)) return -1;
    using namespace lie::qwen_hip::vector;
    hipLaunchKernelGGL(mul_mat_vec_q8_subwave_pairs, dim3(p.grid_x, p.grid_y),
        dim3(p.threads), 0, static_cast<hipStream_t>(stream),
        static_cast<const block_q8_0 *>(b->weights),
        static_cast<const block_q8_1 *>(b->input), b->output);
    return hipGetLastError() == hipSuccess ? 0 : -3;
}
