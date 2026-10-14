/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "internal.h"

static int parse_roots(yaml_document_t *document, yaml_node_t *sequence,
                       const char *role, const char *config_directory,
                       lie_model_config *out, unsigned index, char *error,
                       size_t error_capacity) {
    if (!sequence) return 0;
    if (sequence->type != YAML_SEQUENCE_NODE) {
        lie_config_set_error(error, error_capacity, "model_paths.roots.%s must be a sequence", role);
        return -1;
    }
    for (yaml_node_item_t *item = sequence->data.sequence.items.start;
         item < sequence->data.sequence.items.top; ++item) {
        if (out->root_count[index] == LIE_CONFIG_ROOTS_MAX) {
            lie_config_set_error(error, error_capacity, "too many %s model roots", role);
            return -1;
        }
        yaml_node_t *node = yaml_document_get_node(document, *item);
        char *raw = NULL;
        if (lie_config_scalar_copy(node, &raw, role, error, error_capacity)) return -1;
        char resolved[LIE_CONFIG_PATH_MAX];
        int rc = lie_config_expand_root(raw, config_directory, resolved, sizeof(resolved),
                             error, error_capacity);
        free(raw);
        if (rc) return -1;
        char canonical[PATH_MAX];
        if (realpath(resolved, canonical)) {
            struct stat status;
            if (stat(canonical, &status) || !S_ISDIR(status.st_mode)) {
                lie_config_set_error(error, error_capacity, "%s root is not a directory: %s",
                          role, resolved);
                return -1;
            }
            memcpy(resolved, canonical, strlen(canonical) + 1);
        }
        out->roots[index][out->root_count[index]] = strdup(resolved);
        if (!out->roots[index][out->root_count[index]]) {
            lie_config_set_error(error, error_capacity, "out of memory storing %s root", role);
            return -1;
        }
        ++out->root_count[index];
    }
    return 0;
}


int lie_model_config_load(const char *directory, const char *selected_profile,
                          lie_model_config *out, char *error,
                          size_t error_capacity) {
    if (!out || !error || !error_capacity) return -1;
    memset(out, 0, sizeof(*out));
    error[0] = '\0';
    char *configured_default = NULL;
    if (!directory || !*directory) {
        lie_config_set_error(error, error_capacity, "configuration directory is empty");
        return -1;
    }
    char canonical[PATH_MAX];
    if (lie_config_canonical_directory(directory, canonical, sizeof(canonical), error,
                            error_capacity)) return -1;
    out->config_directory = strdup(canonical);
    if (!out->config_directory) goto no_memory;

    char path[PATH_MAX];
    if (lie_config_join_path(canonical, "config.yaml", path, sizeof(path))) {
        lie_config_set_error(error, error_capacity, "config.yaml path is too long");
        goto fail;
    }
    yaml_input main_file;
    if (lie_config_yaml_open(path, &main_file, error, error_capacity)) goto fail;
    yaml_document_t *document = &main_file.document;
    yaml_node_t *root = lie_config_root_node(&main_file);
    static const char *const top_keys[] = {"version", "model_paths", "profiles"};
    int failed = lie_config_validate_mapping(document, root, top_keys, 3, "config", error,
                                  error_capacity);
    uint64_t version = 0;
    if (!failed && (lie_config_scalar_uint(document, root, "version", "config", 1,
                                &version, NULL, error, error_capacity) != 1 ||
                    version != 1)) {
        lie_config_set_error(error, error_capacity, "config.version must be 1");
        failed = 1;
    }

    yaml_node_t *model_paths = !failed ? lie_config_mapping_value(document, root, "model_paths") : NULL;
    if (!failed && model_paths) {
        static const char *const keys[] = {"recursive", "roots"};
        failed = lie_config_validate_mapping(document, model_paths, keys, 2,
                                  "model_paths", error, error_capacity);
        if (!failed && lie_config_scalar_bool(document, model_paths, "recursive",
                                   "model_paths", &out->recursive_search, NULL,
                                   error, error_capacity) < 0) failed = 1;
        yaml_node_t *roots = !failed ? lie_config_mapping_value(document, model_paths, "roots") : NULL;
        if (!failed && roots) {
            static const char *const root_keys[] = {"base", "mtp", "vision"};
            failed = lie_config_validate_mapping(document, roots, root_keys, 3,
                                      "model_paths.roots", error, error_capacity);
            if (!failed && parse_roots(document, lie_config_mapping_value(document, roots, "base"),
                                       "base", canonical, out, 0, error,
                                       error_capacity)) failed = 1;
            if (!failed && parse_roots(document, lie_config_mapping_value(document, roots, "mtp"),
                                       "mtp", canonical, out, 1, error,
                                       error_capacity)) failed = 1;
            if (!failed && parse_roots(document, lie_config_mapping_value(document, roots, "vision"),
                                       "vision", canonical, out, 2, error,
                                       error_capacity)) failed = 1;
        }
    }

    yaml_node_t *profiles = !failed ? lie_config_mapping_value(document, root, "profiles") : NULL;
    if (!failed && profiles) {
        static const char *const keys[] = {"directory", "default"};
        failed = lie_config_validate_mapping(document, profiles, keys, 2,
                                  "profiles", error, error_capacity);
        if (!failed && lie_config_scalar_string(document, profiles, "directory", "profiles",
                                     &out->profile_directory, false, error,
                                     error_capacity) < 0) failed = 1;
        if (!failed && lie_config_scalar_string(document, profiles, "default", "profiles",
                                     &configured_default, true, error,
                                     error_capacity) < 0) failed = 1;
    }
    lie_config_yaml_close(&main_file);
    if (failed) goto fail;

    if (!out->profile_directory) out->profile_directory = strdup("profiles");
    if (!out->profile_directory) goto no_memory;
    char profile_directory[PATH_MAX];
    if (out->profile_directory[0] == '/') {
        if (strlen(out->profile_directory) >= sizeof(profile_directory)) {
            lie_config_set_error(error, error_capacity, "profile directory path is too long");
            goto fail;
        }
        memcpy(profile_directory, out->profile_directory,
               strlen(out->profile_directory) + 1);
    } else if (lie_config_join_path(canonical, out->profile_directory, profile_directory,
                         sizeof(profile_directory))) {
        lie_config_set_error(error, error_capacity, "profile directory path is too long");
        goto fail;
    }
    if (realpath(profile_directory, canonical)) {
        free(out->profile_directory);
        out->profile_directory = strdup(canonical);
        if (!out->profile_directory) goto no_memory;
    }
    if (selected_profile && *selected_profile) {
        out->default_profile = strdup(selected_profile);
        free(configured_default);
        configured_default = NULL;
        if (!out->default_profile) goto no_memory;
    } else {
        out->default_profile = configured_default;
        configured_default = NULL;
    }
    if (!out->default_profile) return 0;
    if (!*out->default_profile || strlen(out->default_profile) > 128) {
        lie_config_set_error(error, error_capacity, "selected profile name is empty or too long");
        goto fail;
    }
    for (const char *p = out->default_profile; *p; ++p)
        if (!( (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z') ||
               (*p >= '0' && *p <= '9') || *p == '-' || *p == '_' || *p == '.') ) {
            lie_config_set_error(error, error_capacity, "selected profile name contains an unsafe character");
            goto fail;
        }
    if (lie_config_join_path(out->profile_directory, out->default_profile, path, sizeof(path)) ||
        strlen(path) + sizeof(".yaml") > sizeof(path)) {
        lie_config_set_error(error, error_capacity, "profile file path is too long");
        goto fail;
    }
    strcat(path, ".yaml");
    yaml_input profile_file;
    if (lie_config_yaml_open(path, &profile_file, error, error_capacity)) goto fail;
    failed = lie_config_parse_profile(&profile_file.document, lie_config_root_node(&profile_file),
                           out->default_profile, out, error, error_capacity);
    lie_config_yaml_close(&profile_file);
    if (failed) goto fail;
    return 0;

no_memory:
    lie_config_set_error(error, error_capacity, "out of memory loading model configuration");
fail:
    free(configured_default);
    lie_model_config_clear(out);
    return -1;
}

