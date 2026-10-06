/* SPDX-License-Identifier: MIT */
/* Additive current-prefill observer. Frozen path observers stay unchanged;
 * these readbacks/diagnostic waits are excluded from performance measurements. */
#include "cuda_qwen_dynamic_model_capture.c"

lie_status __real_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==139264 && a->capacity==262151 && prompt_pool_calls<768 && !qsa_decode_calls);
    check(!a->queries.data && !a->scores.data && !a->row_status.data);
    prompt_trace(1,prompt_pool_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_pool_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    check(capacity==139264 && a->capacity==262151);
    if(a->rows==1) {
        check(active_multi && qsa_decode_calls==multi_model_calls && a->context==131073u+multi_model_calls/12u);
        return __real_lie_cuda_qsa_rows_storage_guarded_enqueue(a,capacity,guard,e);
    }
    check(prompt_rows_calls<6144);
    check(prompt_rows_calls==qsa_prompt_calls && !qsa_decode_calls);
    prompt_trace(2,prompt_rows_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_qsa_rows_storage_guarded_enqueue(a,capacity,guard,e);
}
lie_status __real_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    check(capacity==139264 && a->capacity==262151 && a->rows==256);
    check(prompt_attention_calls<6144 && qsa_prompt_calls==prompt_attention_calls+1 && !qsa_decode_calls);
    prompt_trace(4,prompt_attention_calls++,a->position,a->rows,a->context,a->stream);
    return __real_lie_cuda_attention_storage_enqueue(a,capacity,e);
}


static unsigned dynamic_ensures;
static FILE *dynamic_cache_file;
lie_status __real_lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *,uint32_t,lie_error *);
lie_status __wrap_lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *state,uint32_t needed,lie_error *e) {
    lie_cuda_qwen_state_status before,after;lie_cuda_qwen_cache_status cache,previous;
    check(lie_cuda_qwen_state_snapshot(state,&before,e)==LIE_OK);
    check(lie_cuda_qwen_state_cache_snapshot(state,&previous,e)==LIE_OK);
    check(dynamic_ensures<256 && before.phase==LIE_QWEN_STATE_IDLE && !before.holds);
    check(before.position==(dynamic_ensures?PROMPT+dynamic_ensures-1:0));
    check(needed==PROMPT+(dynamic_ensures?dynamic_ensures-1:0)+8);
    check(previous.capacity==(dynamic_ensures?139264:256) && previous.version==(dynamic_ensures?1:0));
    lie_status r=__real_lie_cuda_qwen_state_cache_ensure(state,needed,e);if(r!=LIE_OK)return r;
    check(lie_cuda_qwen_state_snapshot(state,&after,e)==LIE_OK);
    check(before.position==after.position && before.rows==after.rows && before.current==after.current &&
          before.holds==after.holds && before.generation==after.generation && before.phase==after.phase);
    check(lie_cuda_qwen_state_cache_snapshot(state,&cache,e)==LIE_OK);
    check(cache.capacity==139264 && cache.limit==262151 && cache.version==1 &&
          cache.accounted_bytes==UINT64_C(12)*139264*1408 && cache.payload_bytes==cache.accounted_bytes &&
          cache.allocated_bytes>=cache.payload_bytes && cache.reserved_bytes>=cache.allocated_bytes);
    if(!dynamic_cache_file) {
        const char *root=getenv("LIE_STATE_LOGITS_CAPTURE_DIR");char path[1024];
        int n=snprintf(path,sizeof(path),"%s/cache-admission.json",root);
        check(root && n>0 && (size_t)n<sizeof(path));dynamic_cache_file=fopen(path,"wx");
        check(dynamic_cache_file && fputc('[',dynamic_cache_file)!=EOF);
    }
    check(fprintf(dynamic_cache_file,"%s{\"needed\":%u,\"position\":%u,\"before_capacity\":%u,\"capacity\":%u,\"version\":%"PRIu64",\"accounted_bytes\":%"PRIu64",\"payload_bytes\":%"PRIu64",\"allocated_bytes\":%"PRIu64",\"reserved_bytes\":%"PRIu64"}",
          dynamic_ensures?",":"",needed,before.position,previous.capacity,cache.capacity,cache.version,
          cache.accounted_bytes,cache.payload_bytes,cache.allocated_bytes,cache.reserved_bytes)>0);
    ++dynamic_ensures;return r;
}
__attribute__((destructor)) static void finish_dynamic_cache(void) {
    if(!getenv("LIE_STATE_LOGITS_CAPTURE_DIR"))return;
    check(dynamic_ensures==256 && dynamic_cache_file);
    check(fputs("]\n",dynamic_cache_file)!=EOF && !fclose(dynamic_cache_file));dynamic_cache_file=NULL;
}
