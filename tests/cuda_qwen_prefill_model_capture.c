/* SPDX-License-Identifier: MIT */
/* Additive current-prefill observer. Frozen path observers stay unchanged;
 * these readbacks/diagnostic waits are excluded from performance measurements. */
#include "cuda_qwen_path_model_capture.c"

lie_status __real_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==262151 && a->capacity==262151 && prompt_pool_calls<768 && !qsa_decode_calls);
    check(!a->queries.data && !a->scores.data && !a->row_status.data);
    prompt_trace(1,prompt_pool_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_pool_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==262151 && a->capacity==262151 && prompt_rows_calls<6144);
    check(prompt_rows_calls==qsa_prompt_calls && !qsa_decode_calls);
    prompt_trace(2,prompt_rows_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_rows_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    check(capacity==262151 && a->capacity==262151 && a->rows==256);
    check(prompt_attention_calls<6144 && qsa_prompt_calls==prompt_attention_calls+1 && !qsa_decode_calls);
    prompt_trace(4,prompt_attention_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_attention_storage_enqueue(a,capacity,e);
}
