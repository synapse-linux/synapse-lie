/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "internal.h"
#include "lie/reasoning.h"

static int parse_cache_policy(yaml_document_t *document, yaml_node_t *node,
                              lie_model_profile *profile, char *error,
                              size_t error_capacity) {
    static const char *const keys[] = {
        "enabled", "text_prefix", "capture_finish", "min_tokens",
        "cold_max_tokens", "continued_interval_tokens",
        "boundary_trim_tokens", "boundary_align_tokens"};
    if (!node) return 0;
    if (lie_config_validate_mapping(document, node, keys, sizeof(keys) / sizeof(keys[0]),
                         "kv_cache.policy", error, error_capacity)) return -1;
    lie_cache_policy policy;
    lie_cache_policy_init(&policy);
    bool was_set = false;
    if (lie_config_scalar_bool(document, node, "enabled", "kv_cache.policy", &policy.enabled,
                    &was_set, error, error_capacity) < 0 ||
        lie_config_scalar_bool(document, node, "text_prefix", "kv_cache.policy", &policy.text_prefix,
                    NULL, error, error_capacity) < 0 ||
        lie_config_scalar_bool(document, node, "capture_finish", "kv_cache.policy", &policy.capture_finish,
                    NULL, error, error_capacity) < 0) return -1;
    struct field { const char *name; uint32_t *value; uint32_t maximum; } fields[] = {
        {"min_tokens", &policy.min_tokens, 1048576u},
        {"cold_max_tokens", &policy.cold_max_tokens, 1048576u},
        {"continued_interval_tokens", &policy.continued_interval_tokens, 1048576u},
        {"boundary_trim_tokens", &policy.boundary_trim_tokens, 1048576u},
        {"boundary_align_tokens", &policy.boundary_align_tokens, 1048576u}
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, node, fields[i].name, "kv_cache.policy",
                                 fields[i].maximum, &value, NULL, error,
                                 error_capacity);
        if (present < 0) return -1;
        if (present) *fields[i].value = (uint32_t)value;
    }
    /* Zero is part of the core policy, including disabled alignment and
     * continued capture. Do not impose a YAML-only positive-value rule. */
    profile->cache_policy = policy;
    profile->cache_policy_set = true;
    return 0;
}

int lie_config_parse_profile(yaml_document_t *document, yaml_node_t *root,
                         const char *selected, lie_model_config *out,
                         char *error, size_t error_capacity) {
    static const char *const top_keys[] = {
        "version", "id", "model", "prefill", "serving", "mtp", "vision",
        "kv_cache", "generation"};
    if (lie_config_validate_mapping(document, root, top_keys,
                         sizeof(top_keys) / sizeof(top_keys[0]), "profile",
                         error, error_capacity)) return -1;
    uint64_t version = 0;
    if (lie_config_scalar_uint(document, root, "version", "profile", 1, &version, NULL,
                    error, error_capacity) != 1 || version != 1) {
        lie_config_set_error(error, error_capacity, "profile.version must be 1");
        return -1;
    }
    if (lie_config_scalar_string(document, root, "id", "profile", &out->profile.id,
                      false, error, error_capacity) != 1 ||
        !out->profile.id || !*out->profile.id) {
        lie_config_set_error(error, error_capacity, "profile.id is required");
        return -1;
    }
    if (strcmp(out->profile.id, selected)) {
        lie_config_set_error(error, error_capacity,
                  "profile id '%s' does not match selected name '%s'",
                  out->profile.id, selected);
        return -1;
    }

    yaml_node_t *model = lie_config_mapping_value(document, root, "model");
    if (model) {
        static const char *const keys[] = {"path", "context", "rope_scaling"};
        if (lie_config_validate_mapping(document, model, keys, 3, "model", error,
                             error_capacity)) return -1;
        if (lie_config_scalar_string(document, model, "path", "model",
                          &out->profile.model_path, true, error,
                          error_capacity) < 0) return -1;
        if (out->profile.model_path && !*out->profile.model_path) {
            free(out->profile.model_path);
            out->profile.model_path = NULL;
        }
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, model, "context", "model",
                                  1048576, &value, &out->profile.context_set,
                                  error, error_capacity);
        if (present < 0) return -1;
        if (present) {
            if (value < 128) {
                lie_config_set_error(error, error_capacity, "model.context must be at least 128");
                return -1;
            }
            out->profile.context = (uint32_t)value;
        }
        if (lie_config_scalar_string(document, model, "rope_scaling", "model",
                          &out->profile.rope_scaling, false, error,
                          error_capacity) < 0) return -1;
        if (out->profile.rope_scaling) {
            lie_rope_profile parsed;
            if (!lie_rope_profile_parse(out->profile.rope_scaling, &parsed)) {
                lie_config_set_error(error, error_capacity, "model.rope_scaling is unsupported");
                return -1;
            }
        }
    }

    yaml_node_t *mtp = lie_config_mapping_value(document, root, "mtp");
    if (mtp) {
        static const char *const keys[] = {"enabled", "path", "draft_tokens"};
        if (lie_config_validate_mapping(document, mtp, keys, 3, "mtp", error,
                             error_capacity)) return -1;
        if (lie_config_scalar_bool(document, mtp, "enabled", "mtp",
                        &out->profile.mtp_enabled,
                        &out->profile.mtp_enabled_set, error,
                        error_capacity) < 0 ||
            lie_config_scalar_string(document, mtp, "path", "mtp", &out->profile.mtp_path,
                          true, error, error_capacity) < 0) return -1;
        if (out->profile.mtp_path && !*out->profile.mtp_path) {
            free(out->profile.mtp_path);
            out->profile.mtp_path = NULL;
        }
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, mtp, "draft_tokens", "mtp",
                                  LIE_MTP_MAX_DRAFT, &value,
                                  &out->profile.mtp_draft_tokens_set, error,
                                  error_capacity);
        if (present < 0) return -1;
        if (present) out->profile.mtp_draft_tokens = (uint32_t)value;
        if (!out->profile.mtp_enabled_set && out->profile.mtp_path &&
            *out->profile.mtp_path) {
            out->profile.mtp_enabled = true;
            out->profile.mtp_enabled_set = true;
        }
        if (out->profile.mtp_enabled && out->profile.mtp_draft_tokens_set &&
            !out->profile.mtp_draft_tokens) {
            lie_config_set_error(error, error_capacity, "mtp.draft_tokens must be positive when MTP is enabled");
            return -1;
        }
        if (!out->profile.mtp_enabled &&
            out->profile.mtp_draft_tokens_set &&
            out->profile.mtp_draft_tokens) {
            lie_config_set_error(error, error_capacity,
                      "mtp.draft_tokens requires mtp.enabled: true");
            return -1;
        }
    }

    yaml_node_t *prefill = lie_config_mapping_value(document, root, "prefill");
    if (prefill) {
        static const char *const keys[] = {"chunk_tokens", "capacity_tokens"};
        if (lie_config_validate_mapping(document, prefill, keys, 2, "prefill", error,
                             error_capacity)) return -1;
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, prefill, "chunk_tokens", "prefill",
                                  32768, &value, &out->profile.prefill_chunk_set,
                                  error, error_capacity);
        if (present < 0 || (present && !value)) {
            if (present >= 0) lie_config_set_error(error, error_capacity,
                                        "prefill.chunk_tokens must be positive");
            return -1;
        }
        if (present) out->profile.prefill_chunk_tokens = (uint32_t)value;
        present = lie_config_scalar_uint(document, prefill, "capacity_tokens", "prefill",
                              32768, &value,
                              &out->profile.prefill_capacity_set, error,
                              error_capacity);
        if (present < 0 || (present && !value)) {
            if (present >= 0) lie_config_set_error(error, error_capacity,
                                        "prefill.capacity_tokens must be positive");
            return -1;
        }
        if (present) out->profile.prefill_capacity_tokens = (uint32_t)value;
        if (out->profile.prefill_chunk_set && out->profile.prefill_capacity_set &&
            out->profile.prefill_chunk_tokens > out->profile.prefill_capacity_tokens) {
            lie_config_set_error(error, error_capacity,
                      "prefill.chunk_tokens cannot exceed prefill.capacity_tokens");
            return -1;
        }
    }

    yaml_node_t *serving = lie_config_mapping_value(document, root, "serving");
    if (serving) {
        static const char *const keys[] = {"max_active"};
        if (lie_config_validate_mapping(document, serving, keys, 1, "serving", error,
                             error_capacity)) return -1;
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, serving, "max_active", "serving", 8,
                                  &value, &out->profile.max_active_set, error,
                                  error_capacity);
        if (present < 0 || (present && !value)) {
            if (present >= 0) lie_config_set_error(error, error_capacity,
                                        "serving.max_active must be between 1 and 8");
            return -1;
        }
        if (present) out->profile.max_active = (uint32_t)value;
    }

    yaml_node_t *vision = lie_config_mapping_value(document, root, "vision");
    if (vision) {
        static const char *const keys[] = {"enabled", "path"};
        if (lie_config_validate_mapping(document, vision, keys, 2, "vision", error,
                             error_capacity)) return -1;
        if (lie_config_scalar_bool(document, vision, "enabled", "vision",
                        &out->profile.vision_enabled,
                        &out->profile.vision_enabled_set, error,
                        error_capacity) < 0 ||
            lie_config_scalar_string(document, vision, "path", "vision",
                          &out->profile.vision_path, true, error,
                          error_capacity) < 0) return -1;
        if (out->profile.vision_path && !*out->profile.vision_path) {
            free(out->profile.vision_path);
            out->profile.vision_path = NULL;
        }
        if (!out->profile.vision_enabled_set && out->profile.vision_path &&
            *out->profile.vision_path) {
            out->profile.vision_enabled = true;
            out->profile.vision_enabled_set = true;
        }
    }

    yaml_node_t *cache = lie_config_mapping_value(document, root, "kv_cache");
    if (cache) {
        static const char *const keys[] = {"enabled", "live_sessions", "ram_mb", "policy"};
        if (lie_config_validate_mapping(document, cache, keys, 4, "kv_cache", error,
                             error_capacity)) return -1;
        if (lie_config_scalar_bool(document, cache, "enabled", "kv_cache",
                        &out->profile.kv_cache_enabled,
                        &out->profile.kv_cache_enabled_set, error,
                        error_capacity) < 0 ||
            lie_config_scalar_bool(document, cache, "live_sessions", "kv_cache",
                        &out->profile.kv_live_sessions,
                        &out->profile.kv_live_sessions_set, error,
                        error_capacity) < 0) return -1;
        yaml_node_t *ram=lie_config_mapping_value(document,cache,"ram_mb");
        if(ram){
            if(ram->type!=YAML_SCALAR_NODE||
               strlen((const char*)ram->data.scalar.value)!=ram->data.scalar.length||
               !lie_cache_ram_parse_mb((const char*)ram->data.scalar.value,
                                      &out->profile.kv_cache_ram_bytes)){
                lie_config_set_error(error,error_capacity,
                    "kv_cache.ram_mb must be auto or integer MiB in 0..1048576");
                return -1;
            }
            out->profile.kv_cache_ram_set=true;
        }
        if (parse_cache_policy(document, lie_config_mapping_value(document, cache, "policy"),
                               &out->profile, error, error_capacity)) return -1;
    }

    yaml_node_t *generation = lie_config_mapping_value(document, root, "generation");
    if (generation) {
        static const char *const keys[] = {"max_output_tokens", "thinking", "reasoning_effort",
                                           "reasoning_budget", "preserve_thinking", "require_reasoning_answer",
                                           "require_reasoning_object", "reasoning_answer_reserve", "close_repeated_reasoning_object", "recover_reasoning_draft_eos", "recover_reasoning_eos"};
        if (lie_config_validate_mapping(document, generation, keys, sizeof(keys) / sizeof(keys[0]), "generation", error,
                             error_capacity)) return -1;
        uint64_t value = 0;
        int present = lie_config_scalar_uint(document, generation, "max_output_tokens",
                                  "generation", LIE_CORE_MAX_OUTPUT, &value,
                                  &out->profile.max_output_tokens_set, error,
                                  error_capacity);
        if (present < 0 || (present && !value)) {
            if (present >= 0) lie_config_set_error(error, error_capacity,
                                        "generation.max_output_tokens must be positive");
            return -1;
        }
        if (present) out->profile.max_output_tokens = (uint32_t)value;
        present = lie_config_scalar_uint(document, generation, "reasoning_budget",
                              "generation", LIE_CORE_MAX_OUTPUT, &value,
                              &out->profile.reasoning_budget_set, error,
                              error_capacity);
        if (present < 0) return -1;
        if (present) out->profile.reasoning_budget = (int32_t)value;
        present = lie_config_scalar_uint(document, generation, "reasoning_answer_reserve",
                              "generation", LIE_CORE_MAX_OUTPUT, &value,
                              &out->profile.reasoning_answer_reserve_set, error, error_capacity);
        if (present < 0) return -1;
        if (present) out->profile.reasoning_answer_reserve = (uint32_t)value;
        if (lie_config_scalar_bool(document, generation, "recover_reasoning_eos",
                    "generation", &out->profile.recover_reasoning_eos,
                    &out->profile.recover_reasoning_eos_set, error, error_capacity) < 0)
            return -1;
        if (lie_config_scalar_bool(document, generation, "recover_reasoning_draft_eos",
                    "generation", &out->profile.recover_reasoning_draft_eos,
                    &out->profile.recover_reasoning_draft_eos_set, error, error_capacity) < 0)
            return -1;
        if (lie_config_scalar_bool(document, generation, "close_repeated_reasoning_object",
                    "generation", &out->profile.close_repeated_reasoning_object,
                    &out->profile.close_repeated_reasoning_object_set, error, error_capacity) < 0)
            return -1;
        if (lie_config_scalar_bool(document, generation, "require_reasoning_object",
                    "generation", &out->profile.require_reasoning_object,
                    &out->profile.require_reasoning_object_set, error, error_capacity) < 0)
            return -1;
        if (lie_config_scalar_bool(document, generation, "require_reasoning_answer",
                    "generation", &out->profile.require_reasoning_answer,
                    &out->profile.require_reasoning_answer_set, error, error_capacity) < 0)
            return -1;
        if (lie_config_scalar_bool(document, generation, "preserve_thinking",
                    "generation", &out->profile.preserve_thinking,
                    &out->profile.preserve_thinking_set, error, error_capacity) < 0)
            return -1;
        char *thinking = NULL;
        if (lie_config_scalar_string(document, generation, "thinking", "generation",
                          &thinking, false, error, error_capacity) < 0) return -1;
        if (thinking) {
            if (!strcmp(thinking, "on")) out->profile.thinking_mode = LIE_THINKING_ON;
            else if (!strcmp(thinking, "off")) out->profile.thinking_mode = LIE_THINKING_OFF;
            else {
                free(thinking);
                lie_config_set_error(error, error_capacity, "generation.thinking must be on or off");
                return -1;
            }
            out->profile.thinking_mode_set = true;
            free(thinking);
        }
        char *effort = NULL;
        if (lie_config_scalar_string(document, generation, "reasoning_effort", "generation",
                                     &effort, false, error, error_capacity) < 0) return -1;
        if (effort) {
            lie_reasoning_options options = {0};
            lie_status rc = lie_reasoning_set_effort(&options, effort);
            free(effort);
            if (rc != LIE_OK) {
                lie_config_set_error(error, error_capacity, "invalid generation.reasoning_effort");
                return -1;
            }
            if (out->profile.thinking_mode_set && (lie_thinking_mode)out->profile.thinking_mode != options.mode) {
                lie_config_set_error(error, error_capacity, "generation.thinking conflicts with generation.reasoning_effort");
                return -1;
            }
            out->profile.thinking_mode = options.mode;
            out->profile.thinking_mode_set = true;
            out->profile.reasoning_effort = options.effort;
            out->profile.reasoning_effort_set = true;
        }
    }

    return 0;
}
