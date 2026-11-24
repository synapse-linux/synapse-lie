/* SPDX-License-Identifier: MIT */
#include "lie/core.h"
#include <stdint.h>

void lie_core_options_init(lie_core_options *o) {
    if (!o) return;
    *o = (lie_core_options){.context = 4096,
                            .chunk = LIE_PREFILL_DEFAULT_CHUNK,
                            .max_active = 1,
                            .live_session_cache = true,
                            .prefix_cache_bytes = LIE_PREFIX_CACHE_DEFAULT_BYTES};
    lie_expert_stream_options_init(&o->expert_stream);
    lie_cache_policy_init(&o->cache_policy);
    o->cache_policy.enabled = LIE_DS4_CACHE_POLICY != 0;
}

void lie_prefill_options_init(lie_prefill_options *o) {
    if (o)
        *o = (lie_prefill_options){.abi_version = LIE_PREFILL_ABI,
                                   .struct_bytes = sizeof(*o)};
}

lie_core_options_problem lie_core_options_check(const lie_core_options *o,
                                                const lie_prefill_options *prefill,
                                                bool model_optional) {
    if (!o || (prefill && (prefill->abi_version != LIE_PREFILL_ABI ||
                          prefill->struct_bytes != sizeof(*prefill))))
        return LIE_CORE_OPTIONS_LIMITS;
    const uint32_t capacity = prefill && prefill->capacity_tokens
                                  ? prefill->capacity_tokens : o->chunk;
    if (o->context < 128 || o->context > LIE_CORE_MAX_CONTEXT ||
        !o->chunk || !capacity || capacity > LIE_PREFILL_MAX_CHUNK ||
        o->chunk > capacity || !o->max_active ||
        o->max_active > LIE_DECODE_MAX_ROWS ||
        !lie_rope_profile_name(o->rope_profile))
        return LIE_CORE_OPTIONS_LIMITS;
    if ((o->model_path && !*o->model_path) ||
        (!model_optional && !o->model_path))
        return LIE_CORE_OPTIONS_MODEL;
    if (o->ssd.directory) {
        if (!o->model_path || *o->ssd.directory != '/' ||
            o->ssd.quota_bytes < 4096 || o->ssd.staging_bytes < 32768 ||
            o->ssd.quota_bytes > INT64_MAX || o->ssd.staging_bytes > SIZE_MAX)
            return LIE_CORE_OPTIONS_STORAGE;
    } else if (o->ssd.quota_bytes || o->ssd.staging_bytes)
        return LIE_CORE_OPTIONS_STORAGE;
    /* A requested draft length can use a predictor embedded in model_path.
     * The provider validates that the model really has compatible MTP weights. */
    if (o->mtp_draft_tokens && (!o->model_path || !LIE_MTP ||
                                o->mtp_draft_tokens > LIE_MTP_MAX_DRAFT))
        return LIE_CORE_OPTIONS_MTP;
    if (o->mtp_model_path && (!o->model_path || !LIE_MTP ||
                              !*o->mtp_model_path ||
                              o->mtp_draft_tokens > LIE_MTP_MAX_DRAFT))
        return LIE_CORE_OPTIONS_MTP;
    if (o->vision_model_path && (!o->model_path || !LIE_VISION ||
                                 !*o->vision_model_path))
        return LIE_CORE_OPTIONS_VISION;
    if (!LIE_DS4_CACHE_POLICY && o->cache_policy.enabled)
        return LIE_CORE_OPTIONS_CACHE_POLICY;
    if (lie_expert_stream_options_validate(&o->expert_stream,NULL)!=LIE_OK ||
        (o->expert_stream.enabled && !o->model_path))
        return LIE_CORE_OPTIONS_EXPERT_STREAM;
    return LIE_CORE_OPTIONS_OK;
}
