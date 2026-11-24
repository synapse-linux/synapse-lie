/* SPDX-License-Identifier: MIT */
#include "deepseek41_executor_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIB UINT64_C(1048576)
static atomic_uint_fast64_t model_domains = 1u;

lie_status lie_deepseek41_error(lie_error *e, lie_status status, const char *message) {
    if (e)
        snprintf(e->message, sizeof(e->message), "%s", message);
    return status;
}

lie_status lie_deepseek41_model_owner(const lie_model *m, lie_error *e) {
    if (!m)
        return lie_deepseek41_error(e, LIE_INVALID, "Missing DeepSeek V4.1 model");
    return pthread_equal(m->owner, pthread_self()) ? LIE_OK :
        lie_deepseek41_error(e, LIE_WRONG_OWNER, "DeepSeek V4.1 model belongs to another thread");
}

const char *lie_backend_name(void) { return "deepseek-v4.1-flash-hip"; }
const char *lie_backend_ownership(void) { return "C17 LIE model and streaming core; native HIP stages"; }
const char *lie_backend_dense_sampling(void) { return "owned-C17-dense"; }
const char *lie_backend_source_pin(void) { return "antirez/ds4@b3f50180ec2c7324892be1f50bc83555ccb8d5e7"; }
int lie_backend_is_synthetic(void) { return 0; }
int lie_backend_region_execution_supported(void) { return 1; }

lie_status lie_backend_open_batch(const char *path, const lie_model_options *options,
    uint32_t width, lie_model **out, lie_error *e) {
    if (!path || !*path || !options || options->abi_version != LIE_EXECUTOR_ABI || !out || *out)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 model open");
    if (options->struct_bytes != sizeof(lie_model_load_options))
        return lie_deepseek41_error(e, LIE_UNSUPPORTED, "DeepSeek V4.1 requires --ssd-streaming through the core");
    const lie_model_load_options *load = (const lie_model_load_options *)options;
    if (load->abi_version != LIE_MODEL_LOAD_ABI || load->struct_bytes != sizeof(*load) || load->core_managed_weights != 1u)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 metadata-only envelope");
    if (width != 1u || options->rope_profile != LIE_ROPE_NATIVE)
        return lie_deepseek41_error(e, LIE_UNSUPPORTED, "DeepSeek V4.1 currently requires one sequence and native RoPE");
    uint_fast64_t domain = atomic_load(&model_domains);
    while (domain != UINT64_MAX &&
           !atomic_compare_exchange_weak(&model_domains, &domain, domain + 1u)) {
    }
    if (domain == UINT64_MAX)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 model domains exhausted");
    lie_model *m = calloc(1, sizeof(*m));
    if (!m)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 model owner");
    m->owner = pthread_self();
    lie_deepseek41_model_metadata_info info;
    lie_deepseek41_model_metadata_info_init(&info);
    lie_status status = lie_deepseek41_model_metadata_open(path, domain, 64u * MIB, &m->metadata, e);
    if (status == LIE_OK)
        status = lie_deepseek41_model_metadata_snapshot(m->metadata, &info, e);
    if (status == LIE_OK)
        status = lie_deepseek41_resident_plan_open(m->metadata, &m->fixed, e);
    if (status == LIE_OK)
        status = lie_deepseek41_runtime_plan_make(&info.config, m->fixed, options->context_tokens,
                                                   options->prefill_chunk_tokens, &m->plan, e);
    if (status == LIE_OK)
        status = lie_deepseek41_model_tokenizer_open(m->metadata, 64u * MIB, &m->tokenizer, e);
    if (status == LIE_OK)
        status = lie_deepseek41_gpu_open(m->metadata, &info, m->fixed, &m->plan, &m->gpu, e);
    if (status != LIE_OK) {
        lie_deepseek41_tokenizer_close(&m->tokenizer);
        lie_deepseek41_resident_plan_close(&m->fixed);
        lie_deepseek41_model_metadata_close(&m->metadata);
        free(m);
        return status;
    }
    *out = m;
    return LIE_OK;
}

lie_status lie_model_region_execution(lie_model *m, lie_region_api *api,
    lie_region_resources *resources, lie_error *e) {
    lie_status rc = lie_deepseek41_model_owner(m, e);
    return rc == LIE_OK ? lie_deepseek41_execution_bind(m, api, resources, e) : rc;
}

lie_status lie_model_get_info(lie_model *m, lie_model_info *out, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (!out)
        return lie_deepseek41_error(e, LIE_INVALID, "Missing DeepSeek V4.1 model info output");
    *out = (lie_model_info){
        .abi_version = LIE_EXECUTOR_ABI,
        .context_tokens = m->plan.session.context, .vocab_tokens = LIE_DEEPSEEK41_VOCABULARY,
        .prefill_capacity = m->plan.session.max_rows, .native_batch_capacity = 1u,
        .weights_bytes = m->plan.fixed_bytes, .session_bytes = m->plan.session.kv_bytes,
        .deferred_workspace_bytes = m->plan.session.scratch_bytes + m->plan.blas_workspace_bytes
    };
    return LIE_OK;
}

lie_status lie_model_close(lie_model **ptr, lie_error *e) {
    if (!ptr || !*ptr)
        return LIE_OK;
    lie_model *m = *ptr;
    lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (m->sequence)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 model still owns a sequence");
    status = lie_deepseek41_execution_close(m, e);
    if (status == LIE_OK)
        status = lie_deepseek41_gpu_close(&m->gpu, e);
    if (status != LIE_OK)
        return status;
    lie_deepseek41_tokenizer_close(&m->tokenizer);
    lie_deepseek41_resident_plan_close(&m->fixed);
    lie_deepseek41_model_metadata_close(&m->metadata);
    free(m);
    *ptr = NULL;
    return LIE_OK;
}

lie_status lie_model_tokenize(lie_model *m, const char *text, size_t bytes,
    int32_t *ids, size_t cap, size_t *required, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    return status == LIE_OK ? lie_deepseek41_tokenize(m->tokenizer, text, bytes, 0, ids, cap, required, e) : status;
}

lie_status lie_model_tokenize_literal(lie_model *m, const char *text, size_t bytes,
    int32_t *ids, size_t cap, size_t *required, lie_error *e) {
    return lie_model_tokenize(m, text, bytes, ids, cap, required, e);
}

static lie_status token_flag(lie_model *m, int32_t id, uint32_t *out, bool stop, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (!out || (uint32_t)id >= LIE_DEEPSEEK41_VOCABULARY)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 token flag query");
    *out = stop ? lie_deepseek41_tokenizer_is_stop(m->tokenizer, id) :
                  lie_deepseek41_tokenizer_is_control(m->tokenizer, id);
    return LIE_OK;
}

lie_status lie_model_token_is_control(lie_model *m, int32_t id, uint32_t *out, lie_error *e) {
    return token_flag(m, id, out, false, e);
}

lie_status lie_model_token_is_stop(lie_model *m, int32_t id, uint32_t *out, lie_error *e) {
    return token_flag(m, id, out, true, e);
}

lie_status lie_model_token_text(lie_model *m, int32_t id, char *out, size_t cap,
    size_t *required, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    return status == LIE_OK ? lie_deepseek41_token_text(m->tokenizer, id, out, cap, required, e) : status;
}

lie_status lie_model_chat_tokens_ex(lie_model *m, const lie_chat_template *request,
    int32_t *ids, size_t cap, size_t *required, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    return status == LIE_OK ? lie_deepseek41_chat_tokens(m->tokenizer, request, ids, cap, required, e) : status;
}

lie_status lie_model_chat_tokens(lie_model *m, const lie_chat_message *messages, size_t count,
    int32_t *ids, size_t cap, size_t *required, lie_error *e) {
    const lie_chat_template request = {.messages = messages, .count = count};
    return lie_model_chat_tokens_ex(m, &request, ids, cap, required, e);
}

lie_status lie_model_get_reasoning_format(lie_model *m, lie_reasoning_format *out, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (!out || out->abi_version != LIE_REASONING_FORMAT_ABI || out->struct_bytes != sizeof(*out))
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 reasoning format output");
    *out = (lie_reasoning_format){
        .abi_version = LIE_REASONING_FORMAT_ABI, .struct_bytes = sizeof(*out), .supported = 1u,
        .open_text = "<think>", .close_marker = "</think>", .close_text = "</think>"
    };
    return LIE_OK;
}

lie_status lie_model_reasoning_close_tokens(lie_model *m, int32_t *out, size_t cap,
    size_t *required, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (!required || (!out && cap))
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 reasoning tokens output");
    *required = 1u;
    if (!cap)
        return LIE_BUFFER_SMALL;
    *out = lie_deepseek41_tokenizer_special_id(m->tokenizer, LIE_DEEPSEEK41_TOKEN_THINK_END);
    return LIE_OK;
}
