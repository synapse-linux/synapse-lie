/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "lie/model_config.h"

#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void make_dir(const char *path) {
    assert(mkdir(path, 0700) == 0 || errno == EEXIST);
}

static void write_file(const char *path, const char *contents) {
    FILE *file = fopen(path, "wb");
    assert(file);
    size_t length = strlen(contents);
    assert(fwrite(contents, 1, length, file) == length);
    assert(fclose(file) == 0);
}

static void path_join(char *out, size_t capacity, const char *a, const char *b) {
    int n = snprintf(out, capacity, "%s/%s", a, b);
    assert(n > 0 && (size_t)n < capacity);
}

int main(void) {
    char temporary[] = "/tmp/lie-model-config-XXXXXX";
    char *root = mkdtemp(temporary);
    assert(root);
    const char *existing_home = getenv("HOME");
    char *saved_home = existing_home ? strdup(existing_home) : NULL;
    assert(!existing_home || saved_home);
    assert(setenv("HOME", root, 1) == 0);
    char path[PATH_MAX], nested[PATH_MAX], profiles[PATH_MAX];
    char base[PATH_MAX], mtp[PATH_MAX], vision[PATH_MAX];
    path_join(profiles, sizeof(profiles), root, "profiles");
    path_join(base, sizeof(base), root, "artifacts");
    path_join(mtp, sizeof(mtp), root, "mtp");
    path_join(vision, sizeof(vision), root, "vision");
    make_dir(profiles); make_dir(base); make_dir(mtp); make_dir(vision);
    path_join(nested, sizeof(nested), base, "sdm"); make_dir(nested);
    path_join(path, sizeof(path), nested, "Qwen.gguf"); write_file(path, "fixture");
    path_join(nested, sizeof(nested), mtp, "sdm"); make_dir(nested);
    path_join(path, sizeof(path), nested, "Qwen-MTP.gguf"); write_file(path, "fixture");
    path_join(nested, sizeof(nested), vision, "sdm"); make_dir(nested);
    path_join(path, sizeof(path), nested, "Qwen-Vision.gguf"); write_file(path, "fixture");

    path_join(path, sizeof(path), root, "config.yaml");
    write_file(path,
        "version: 1\n"
        "model_paths:\n"
        "  recursive: true\n"
        "  roots:\n"
        "    base: [\"${HOME}/artifacts\"]\n"
        "    mtp: [\"${HOME}/mtp\"]\n"
        "    vision: [\"${HOME}/vision\"]\n"
        "profiles:\n"
        "  directory: profiles\n"
        "  default: demo\n");
    path_join(path, sizeof(path), profiles, "demo.yaml");
    const char *profile_text =
        "version: 1\n"
        "id: demo\n"
        "model:\n"
        "  path: Qwen.gguf\n"
        "  context: 32768\n"
        "  rope_scaling: yarn2\n"
        "prefill:\n"
        "  chunk_tokens: 1024\n"
        "  capacity_tokens: 4096\n"
        "serving:\n"
        "  max_active: 4\n"
        "mtp:\n"
        "  enabled: true\n"
        "  path: Qwen-MTP.gguf\n"
        "  draft_tokens: 4\n"
        "vision:\n"
        "  enabled: true\n"
        "  path: Qwen-Vision.gguf\n"
        "kv_cache:\n"
        "  enabled: true\n"
        "  live_sessions: true\n"
        "  ram_mb: 64\n"
        "  policy:\n"
        "    enabled: true\n"
        "    text_prefix: false\n"
        "    min_tokens: 128\n"
        "generation:\n"
        "  max_output_tokens: 2048\n"
        "  thinking: off\n"
        "  reasoning_budget: 0\n";
    write_file(path, profile_text);

    lie_model_config config;
    char error[512];
    assert(lie_model_config_load(root, NULL, &config, error, sizeof(error)) == 0);
    assert(config.default_profile && !strcmp(config.default_profile, "demo"));
    assert(config.recursive_search);
    assert(config.profile.id && !strcmp(config.profile.id, "demo"));
    assert(config.profile.context_set && config.profile.context == 32768);
    assert(config.profile.prefill_chunk_set &&
           config.profile.prefill_chunk_tokens == 1024);
    assert(config.profile.prefill_capacity_set &&
           config.profile.prefill_capacity_tokens == 4096);
    assert(config.profile.max_active_set && config.profile.max_active == 4);
    assert(config.profile.mtp_enabled && config.profile.mtp_draft_tokens == 4);
    assert(config.profile.vision_enabled);
    assert(config.profile.kv_cache_ram_set &&
           config.profile.kv_cache_ram_bytes == UINT64_C(64) * 1024u * 1024u);
    assert(config.profile.kv_live_sessions_set &&
           config.profile.kv_live_sessions);
    assert(config.profile.cache_policy_set && !config.profile.cache_policy.text_prefix);
    assert(config.profile.max_output_tokens_set &&
           config.profile.max_output_tokens == 2048);
    assert(config.profile.thinking_mode_set &&
           config.profile.thinking_mode == LIE_THINKING_OFF);
    assert(!strcmp(config.profile.model_path, "Qwen.gguf"));
    assert(!strcmp(config.profile.mtp_path, "Qwen-MTP.gguf"));
    assert(!strcmp(config.profile.vision_path, "Qwen-Vision.gguf"));

    lie_core_options core = {.context = 4096, .chunk = 2048,
                             .prefix_cache_bytes = 1024};
    lie_prefill_options prefill = {.capacity_tokens = 0};
    lie_generation_policy generation = {
        .max_output_tokens = 4096,
        .reasoning = {.mode = LIE_THINKING_ON}};
    const char *model_id = NULL;
    lie_model_config_apply(&config, &core, &prefill, &generation, &model_id);
    assert(model_id && !strcmp(model_id, "demo"));
    assert(core.model_path == config.profile.model_path);
    assert(core.mtp_model_path == config.profile.mtp_path);
    assert(core.vision_model_path == config.profile.vision_path);
    assert(lie_model_config_resolve(&config, &core, error, sizeof(error)) == 0);
    assert(strstr(config.profile.model_path, "/artifacts/sdm/Qwen.gguf"));
    assert(strstr(config.profile.mtp_path, "/mtp/sdm/Qwen-MTP.gguf"));
    assert(strstr(config.profile.vision_path, "/vision/sdm/Qwen-Vision.gguf"));
    assert(core.context == 32768 && core.rope_profile == LIE_ROPE_YARN2);
    assert(core.chunk == 1024 && prefill.capacity_tokens == 4096 &&
           core.max_active == 4);
    assert(core.mtp_draft_tokens == 4);
    assert(core.prefix_cache_bytes == UINT64_C(64) * 1024u * 1024u);
    assert(core.live_session_cache);
    assert(!core.cache_policy.text_prefix);
    assert(generation.max_output_tokens == 2048);
    assert(generation.reasoning.mode == LIE_THINKING_OFF);
    assert(generation.reasoning.budget_set && generation.reasoning.budget_tokens == 0);
    lie_model_config_clear(&config);

    write_file(path,"version: 1\nid: demo\nmodel:\n  path: Qwen.gguf\nkv_cache:\n  ram_mb: auto\n");
    assert(lie_model_config_load(root,"demo",&config,error,sizeof(error))==0);
    assert(config.profile.kv_cache_ram_set&&config.profile.kv_cache_ram_bytes==LIE_CACHE_RAM_AUTO);
    lie_model_config_clear(&config);
    const char *invalid_ram[]={"-1","1048577","AUTO","'1.5'","\"auto\\0junk\""};
    for(unsigned k=0;k<sizeof(invalid_ram)/sizeof(invalid_ram[0]);++k){
        char text[256];snprintf(text,sizeof(text),"version: 1\nid: demo\nkv_cache:\n  ram_mb: %s\n",invalid_ram[k]);
        write_file(path,text);
        assert(lie_model_config_load(root,"demo",&config,error,sizeof(error))!=0);
    }

    write_file(path, "version: 1\nid: demo\nmodel:\n  path: sdm/Qwen.gguf\n");
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) == 0);
    core = (lie_core_options){0};
    lie_model_config_apply(&config, &core, NULL, NULL, NULL);
    assert(lie_model_config_resolve(&config, &core, error, sizeof(error)) == 0);
    assert(strstr(config.profile.model_path, "/artifacts/sdm/Qwen.gguf"));
    lie_model_config_clear(&config);

    write_file(path,
        "version: 1\nid: demo\n"
        "model:\n  path: missing-model.gguf\n"
        "mtp:\n  enabled: true\n  path: missing-mtp.gguf\n  draft_tokens: 4\n"
        "vision:\n  enabled: true\n  path: missing-vision.gguf\n");
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) == 0);
    core = (lie_core_options){0};
    lie_model_config_apply(&config, &core, NULL, NULL, NULL);
    core.model_path = "/cli/base.gguf";
    core.mtp_model_path = "/cli/mtp.gguf";
    core.vision_model_path = "/cli/vision.gguf";
    assert(lie_model_config_resolve(&config, &core, error, sizeof(error)) == 0);
    assert(!strcmp(core.model_path, "/cli/base.gguf"));
    assert(!strcmp(core.mtp_model_path, "/cli/mtp.gguf"));
    assert(!strcmp(core.vision_model_path, "/cli/vision.gguf"));
    lie_model_config_clear(&config);

    write_file(path, profile_text);

    path_join(nested, sizeof(nested), base, "duplicate"); make_dir(nested);
    path_join(path, sizeof(path), nested, "Qwen.gguf"); write_file(path, "fixture");
    path_join(path, sizeof(path), profiles, "demo.yaml"); write_file(path, profile_text);
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) == 0);
    core = (lie_core_options){0};
    lie_model_config_apply(&config, &core, NULL, NULL, NULL);
    assert(lie_model_config_resolve(&config, &core, error, sizeof(error)) != 0);
    assert(strstr(error, "multiple matches"));
    lie_model_config_clear(&config);

    path_join(path, sizeof(path), root, "config.yaml");
    write_file(path, "version: 1\n---\nversion: 1\n");
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) != 0);
    assert(strstr(error, "exactly one YAML document"));

    write_file(path, "version: 1\nunexpected: true\n");
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) != 0);
    assert(strstr(error, "unknown key"));
    write_file(path, "version: 1\nversion: 1\n");
    assert(lie_model_config_load(root, "demo", &config, error, sizeof(error)) != 0);
    assert(strstr(error, "repeats key"));

    /* This test owns its private fixture tree; remove every artifact explicitly. */
    path_join(path, sizeof(path), nested, "Qwen.gguf"); assert(unlink(path) == 0);
    assert(rmdir(nested) == 0);
    path_join(nested, sizeof(nested), base, "sdm");
    path_join(path, sizeof(path), nested, "Qwen.gguf"); assert(unlink(path) == 0);
    assert(rmdir(nested) == 0); assert(rmdir(base) == 0);
    path_join(nested, sizeof(nested), mtp, "sdm");
    path_join(path, sizeof(path), nested, "Qwen-MTP.gguf"); assert(unlink(path) == 0);
    assert(rmdir(nested) == 0); assert(rmdir(mtp) == 0);
    path_join(nested, sizeof(nested), vision, "sdm");
    path_join(path, sizeof(path), nested, "Qwen-Vision.gguf"); assert(unlink(path) == 0);
    assert(rmdir(nested) == 0); assert(rmdir(vision) == 0);
    path_join(path, sizeof(path), profiles, "demo.yaml"); assert(unlink(path) == 0);
    assert(rmdir(profiles) == 0);
    path_join(path, sizeof(path), root, "config.yaml"); assert(unlink(path) == 0);
    assert(rmdir(root) == 0);
    if (saved_home) {
        assert(setenv("HOME", saved_home, 1) == 0);
        free(saved_home);
    } else {
        assert(unsetenv("HOME") == 0);
    }
    puts("YAML model config/profile fixtures passed");
    return 0;
}
