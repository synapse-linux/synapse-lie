/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODEL_CONFIG_H
#define LIE_MODEL_CONFIG_H

#include "lie/cache_policy.h"
#include "lie/core.h"
#include "lie/prefill.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>

#define LIE_CONFIG_ROOTS_MAX 16u
#define LIE_CONFIG_PATH_MAX 4096u

typedef struct {
    char *id;
    char *model_path;
    char *mtp_path;
    char *vision_path;
    uint32_t context;
    bool context_set;
    char *rope_scaling;
    uint32_t prefill_chunk_tokens;
    bool prefill_chunk_set;
    uint32_t prefill_capacity_tokens;
    bool prefill_capacity_set;
    uint32_t max_active;
    bool max_active_set;
    bool mtp_enabled;
    bool mtp_enabled_set;
    uint32_t mtp_draft_tokens;
    bool mtp_draft_tokens_set;
    bool vision_enabled;
    bool vision_enabled_set;
    uint64_t kv_cache_ram_bytes;
    bool kv_cache_ram_set;
    bool kv_cache_enabled;
    bool kv_cache_enabled_set;
    bool kv_live_sessions;
    bool kv_live_sessions_set;
    lie_cache_policy cache_policy;
    bool cache_policy_set;
    uint32_t max_output_tokens;
    bool max_output_tokens_set;
    int32_t reasoning_budget;
    bool reasoning_budget_set;
    int thinking_mode;
    bool thinking_mode_set;
    bool preserve_thinking;
    bool preserve_thinking_set;
    lie_reasoning_effort reasoning_effort;
    bool reasoning_effort_set;
    bool require_reasoning_answer, require_reasoning_answer_set;
    bool close_repeated_reasoning_object, close_repeated_reasoning_object_set;
    bool require_reasoning_object, require_reasoning_object_set;
    bool recover_reasoning_draft_eos, recover_reasoning_draft_eos_set;
    bool recover_reasoning_eos, recover_reasoning_eos_set;
    uint32_t reasoning_answer_reserve;
    bool reasoning_answer_reserve_set;
} lie_model_profile;

typedef struct {
    char *config_directory;
    char *default_profile;
    char *profile_directory;
    char *roots[3][LIE_CONFIG_ROOTS_MAX]; /* base, MTP, vision */
    size_t root_count[3];
    bool recursive_search;
    lie_model_profile profile;
} lie_model_config;

/* Load config.yaml and its selected/default profiles/<name>.yaml. This is an
 * explicit opt-in; callers must not load a profile during no-model startup.
 * Model path lookup is delayed until after command-line overrides are applied.
 * Strings referenced by applied core options remain owned by this config and
 * must not be used after lie_model_config_clear(). */
int lie_model_config_load(const char *directory, const char *selected_profile,
                          lie_model_config *out, char *error,
                          size_t error_capacity);
/* Resolve configured artifact values after CLI overrides have been applied.
 * Only paths still owned by the selected profile are looked up. */
int lie_model_config_resolve(lie_model_config *config, lie_core_options *core,
                             char *error, size_t error_capacity);
void lie_model_config_clear(lie_model_config *config);

/* Apply only values actually present in the selected profile. */
void lie_model_config_apply(const lie_model_config *config,
                            lie_core_options *core,
                            lie_prefill_options *prefill,
                            lie_generation_policy *generation,
                            const char **model_id);

/* Shared opt-in CLI selection for bench and server. Returns 1 with a process-
 * lifetime config, 0 when no --config-dir was requested, or -1 on error.
 * --profile requires --config-dir; both flags may appear in either order. */
int lie_model_config_cli_open(int argc, char *const argv[],
                              lie_model_config **out,
                              char *error, size_t error_capacity);
/* Diagnostic control-plane view; performs no model load or GPU operation. */
int lie_model_config_print_resolved(FILE *out, const lie_model_config *config,
                                     const lie_core_options *core,
                                     const lie_prefill_options *prefill,
                                     const lie_generation_policy *generation);

#endif
