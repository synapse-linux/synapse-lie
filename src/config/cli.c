/* SPDX-License-Identifier: MIT */
#include "lie/model_config.h"

#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lie_model_config process_config;
static bool process_config_open;

static void close_process_config(void) {
    if (process_config_open) lie_model_config_clear(&process_config);
    process_config_open = false;
}

int lie_model_config_cli_open(int argc, char *const argv[],
                              lie_model_config **out,
                              char *error, size_t error_capacity) {
    if (!out || !error || !error_capacity || argc < 0 || !argv) return -1;
    *out = NULL;
    error[0] = '\0';
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "--build-info"))
            return 0;
    const char *directory = NULL, *profile = NULL;
    for (int i = 1; i < argc; ++i) {
        bool config_dir = !strcmp(argv[i], "--config-dir");
        bool profile_name = !strcmp(argv[i], "--profile");
        if (!config_dir && !profile_name) continue;
        if (++i == argc || !argv[i] || !*argv[i] || argv[i][0] == '-') {
            snprintf(error, error_capacity, "%s requires a value",
                     config_dir ? "--config-dir" : "--profile");
            return -1;
        }
        const char **target = config_dir ? &directory : &profile;
        if (*target) {
            snprintf(error, error_capacity, "%s may appear only once",
                     config_dir ? "--config-dir" : "--profile");
            return -1;
        }
        *target = argv[i];
    }
    if (!directory && !profile) return 0;
    if (!directory) {
        snprintf(error, error_capacity, "--profile requires --config-dir");
        return -1;
    }
    if (process_config_open) {
        snprintf(error, error_capacity, "model configuration is already open");
        return -1;
    }
    if (lie_model_config_load(directory, profile, &process_config,
                              error, error_capacity)) return -1;
    process_config_open = true;
    if (atexit(close_process_config)) {
        close_process_config();
        snprintf(error, error_capacity, "cannot register model configuration cleanup");
        return -1;
    }
    *out = &process_config;
    return 1;
}

int lie_model_config_print_resolved(FILE *out, const lie_model_config *config,
                                     const lie_core_options *core,
                                     const lie_prefill_options *prefill,
                                     const lie_generation_policy *generation) {
    if (!out || !config || !core || !prefill || !generation) return -1;
    json_object *root = json_object_new_object();
    if (!root) return -1;
#define STRING(name, value) json_object_object_add(root, name, (value) ? json_object_new_string(value) : NULL)
#define NUMBER(name, value) json_object_object_add(root, name, json_object_new_int64((int64_t)(value)))
    STRING("profile_id", config->profile.id);
    STRING("model_path", core->model_path);
    STRING("mtp_path", core->mtp_model_path);
    STRING("vision_path", core->vision_model_path);
    NUMBER("context", core->context);
    NUMBER("chunk", core->chunk);
    NUMBER("max_active", core->max_active);
    NUMBER("rope_profile", core->rope_profile);
    NUMBER("mtp_draft_tokens", core->mtp_draft_tokens);
    STRING("cache_budget_mode",core->prefix_cache_bytes==LIE_CACHE_RAM_AUTO?
           "auto":core->prefix_cache_bytes?"explicit":"off");
    if(core->prefix_cache_bytes==LIE_CACHE_RAM_AUTO)
        json_object_object_add(root,"prefix_cache_bytes",NULL);
    else NUMBER("prefix_cache_bytes", core->prefix_cache_bytes);
    json_object_object_add(root, "live_session_cache",
                           json_object_new_boolean(core->live_session_cache));
    NUMBER("cache_min_tokens", core->cache_policy.min_tokens);
    NUMBER("cache_cold_max_tokens", core->cache_policy.cold_max_tokens);
    NUMBER("cache_continued_interval_tokens", core->cache_policy.continued_interval_tokens);
    NUMBER("cache_boundary_trim_tokens", core->cache_policy.boundary_trim_tokens);
    NUMBER("cache_boundary_align_tokens", core->cache_policy.boundary_align_tokens);
    NUMBER("prefill_capacity_tokens", prefill->capacity_tokens);
    NUMBER("max_output_tokens", generation->max_output_tokens);
    json_object_object_add(root, "temperature", json_object_new_double(generation->temperature));
    NUMBER("top_k", generation->top_k);
    json_object_object_add(root, "top_p", json_object_new_double(generation->top_p));
    NUMBER("thinking_mode", generation->reasoning.mode);
    NUMBER("reasoning_effort", generation->reasoning.effort);
    NUMBER("reasoning_budget", generation->reasoning.budget_tokens);
    NUMBER("reasoning_answer_reserve", generation->reasoning_answer_reserve);
    json_object_object_add(root, "recover_reasoning_eos",
                           json_object_new_boolean(generation->recover_reasoning_eos));
    json_object_object_add(root, "recover_reasoning_draft_eos",
                           json_object_new_boolean(generation->recover_reasoning_draft_eos));
    json_object_object_add(root, "close_repeated_reasoning_object",
                           json_object_new_boolean(generation->close_repeated_reasoning_object));
    json_object_object_add(root, "require_reasoning_object",
                           json_object_new_boolean(generation->require_reasoning_object));
    json_object_object_add(root, "require_reasoning_answer",
                           json_object_new_boolean(generation->require_reasoning_answer));
    json_object_object_add(root, "preserve_thinking",
                           json_object_new_boolean(!generation->reasoning.discard_history));
    json_object_object_add(root, "cache_enabled",
                           json_object_new_boolean(core->cache_policy.enabled));
    json_object_object_add(root, "cache_text_prefix",
                           json_object_new_boolean(core->cache_policy.text_prefix));
    json_object_object_add(root, "cache_capture_finish",
                           json_object_new_boolean(core->cache_policy.capture_finish));
#undef STRING
#undef NUMBER
    const char *json = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    int rc = !json || fprintf(out, "%s\n", json) < 0 ? -1 : 0;
    json_object_put(root);
    return rc;
}
