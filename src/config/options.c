/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "internal.h"

void lie_model_config_clear(lie_model_config *config) {
    if (!config) return;
    free(config->config_directory);
    free(config->default_profile);
    free(config->profile_directory);
    for (size_t role = 0; role < 3; ++role)
        for (size_t i = 0; i < config->root_count[role]; ++i)
            free(config->roots[role][i]);
    free(config->profile.id);
    free(config->profile.model_path);
    free(config->profile.mtp_path);
    free(config->profile.vision_path);
    free(config->profile.rope_scaling);
    memset(config, 0, sizeof(*config));
}

void lie_model_config_apply(const lie_model_config *config,
                            lie_core_options *core,
                            lie_prefill_options *prefill,
                            lie_generation_policy *generation,
                            const char **model_id) {
    if (!config || !core) return;
    const lie_model_profile *profile = &config->profile;
    if (profile->model_path) core->model_path = profile->model_path;
    if (profile->mtp_enabled_set) {
        core->mtp_model_path = profile->mtp_enabled ? profile->mtp_path : NULL;
        if (profile->mtp_draft_tokens_set)
            core->mtp_draft_tokens = profile->mtp_draft_tokens;
        else if (profile->mtp_enabled)
            core->mtp_draft_tokens = 0; /* Provider selects its own draft limit. */
        else if (!profile->mtp_enabled)
            core->mtp_draft_tokens = 0;
    }
    if (profile->vision_enabled_set)
        core->vision_model_path = profile->vision_enabled ? profile->vision_path : NULL;
    if (profile->context_set) core->context = profile->context;
    if (profile->prefill_chunk_set) core->chunk = profile->prefill_chunk_tokens;
    if (profile->prefill_capacity_set && prefill)
        prefill->capacity_tokens = profile->prefill_capacity_tokens;
    if (profile->max_active_set) core->max_active = profile->max_active;
    if (profile->rope_scaling) {
        lie_rope_profile parsed;
        if (lie_rope_profile_parse(profile->rope_scaling, &parsed))
            core->rope_profile = parsed;
    }
    if (profile->kv_cache_ram_set)
        core->prefix_cache_bytes = profile->kv_cache_ram_bytes;
    if (profile->kv_live_sessions_set)
        core->live_session_cache = profile->kv_live_sessions;
    if (profile->kv_cache_enabled_set && !profile->kv_cache_enabled) {
        core->prefix_cache_bytes = 0;
        core->live_session_cache = false;
    }
    if (profile->cache_policy_set) core->cache_policy = profile->cache_policy;
    if (profile->kv_cache_enabled_set && !profile->kv_cache_enabled)
        core->cache_policy.enabled = false;
    if (profile->max_output_tokens_set && generation)
        generation->max_output_tokens = profile->max_output_tokens;
    if (profile->recover_reasoning_eos_set && generation)
        generation->recover_reasoning_eos = profile->recover_reasoning_eos;
    if (profile->recover_reasoning_draft_eos_set && generation)
        generation->recover_reasoning_draft_eos = profile->recover_reasoning_draft_eos;
    if (profile->close_repeated_reasoning_object_set && generation)
        generation->close_repeated_reasoning_object = profile->close_repeated_reasoning_object;
    if (profile->require_reasoning_object_set && generation)
        generation->require_reasoning_object = profile->require_reasoning_object;
    if (profile->reasoning_answer_reserve_set && generation)
        generation->reasoning_answer_reserve = profile->reasoning_answer_reserve;
    if (profile->require_reasoning_answer_set && generation)
        generation->require_reasoning_answer = profile->require_reasoning_answer;
    if (profile->thinking_mode_set && generation)
        generation->reasoning.mode = (lie_thinking_mode)profile->thinking_mode;
    if (profile->reasoning_effort_set && generation)
        generation->reasoning.effort = profile->reasoning_effort;
    if (profile->preserve_thinking_set && generation)
        generation->reasoning.discard_history = !profile->preserve_thinking;
    if (profile->reasoning_budget_set && generation) {
        generation->reasoning.budget_tokens = (uint32_t)profile->reasoning_budget;
        generation->reasoning.budget_set = true;
    }
    if (profile->id && model_id) *model_id = profile->id;
}
