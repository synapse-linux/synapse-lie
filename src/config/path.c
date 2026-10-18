/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "internal.h"


typedef struct {
    const char *basename;
    char *match;
    size_t matches;
    size_t visited;
    bool depth_limit_reached;
    bool entry_limit_reached;
    char *error;
    size_t error_capacity;
} search_state;

static struct passwd *current_user(void) {
    struct passwd *entry = getpwuid(getuid());
    if (entry) return entry;
    const char *username = getenv("USER");
    return username && *username ? getpwnam(username) : NULL;
}

static int expand_variables(const char *input, char *out, size_t capacity,
                            char *error, size_t error_capacity) {
    char expanded[PATH_MAX];
    size_t used = 0;
    struct passwd *user = current_user();
    const char *home = getenv("HOME");
    if ((!home || !*home) && user) home = user->pw_dir;
    const char *username = user ? user->pw_name : getenv("USER");
    for (size_t i = 0; input[i];) {
        const char *replacement = NULL;
        size_t consumed = 0;
        if (!strncmp(input + i, "${HOME}", 7)) {
            replacement = home;
            consumed = 7;
        } else if (!strncmp(input + i, "${USER}", 7)) {
            replacement = username;
            consumed = 7;
        }
        if (consumed) {
            if (!replacement || !*replacement) {
                lie_config_set_error(error, error_capacity, "cannot expand path variable in '%s'", input);
                return -1;
            }
            size_t length = strlen(replacement);
            if (length >= sizeof(expanded) - used) goto too_long;
            memcpy(expanded + used, replacement, length);
            used += length;
            i += consumed;
        } else if (input[i] == '$' && input[i + 1] == '{') {
            lie_config_set_error(error, error_capacity, "unsupported path variable in '%s'", input);
            return -1;
        } else {
            if (used + 1 >= sizeof(expanded)) goto too_long;
            expanded[used++] = input[i++];
        }
    }
    expanded[used] = '\0';
    if (used >= capacity) goto too_long;
    memcpy(out, expanded, used + 1);
    return 0;
too_long:
    lie_config_set_error(error, error_capacity, "expanded path is too long: %s", input);
    return -1;
}

int lie_config_expand_root(const char *input, const char *config_directory,
                       char *out, size_t capacity, char *error,
                       size_t error_capacity) {
    char expanded[PATH_MAX];
    if (expand_variables(input, expanded, sizeof(expanded), error,
                         error_capacity)) return -1;
    if (expanded[0] == '/') {
        if (strlen(expanded) >= capacity) {
            lie_config_set_error(error, error_capacity, "expanded path is too long: %s", input);
            return -1;
        }
        memcpy(out, expanded, strlen(expanded) + 1);
        return 0;
    }
    if (lie_config_join_path(config_directory, expanded, out, capacity)) {
        lie_config_set_error(error, error_capacity, "expanded path is too long: %s", input);
        return -1;
    }
    return 0;
}


static int regular_file(const char *path, char *resolved, size_t capacity) {
    struct stat status;
    char canonical[PATH_MAX];
    if (!realpath(path, canonical) || stat(canonical, &status) ||
        !S_ISREG(status.st_mode) || strlen(canonical) >= capacity)
        return -1;
    memcpy(resolved, canonical, strlen(canonical) + 1);
    return 0;
}

static int search_directory(search_state *state, const char *directory,
                            unsigned depth) {
    if (depth > SEARCH_DEPTH_LIMIT) {
        state->depth_limit_reached = true;
        return 0;
    }
    if (state->visited >= SEARCH_ENTRY_LIMIT) {
        state->entry_limit_reached = true;
        return 0;
    }
    DIR *stream = opendir(directory);
    if (!stream) return 0;
    struct dirent *entry;
    while ((entry = readdir(stream))) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        if (++state->visited > SEARCH_ENTRY_LIMIT) {
            state->entry_limit_reached = true;
            break;
        }
        char child[PATH_MAX];
        if (lie_config_join_path(directory, entry->d_name, child, sizeof(child))) continue;
        struct stat status;
        if (lstat(child, &status)) continue;
        if (S_ISDIR(status.st_mode)) {
            if (depth < SEARCH_DEPTH_LIMIT)
                (void)search_directory(state, child, depth + 1);
            else
                state->depth_limit_reached = true;
        } else if (S_ISREG(status.st_mode) &&
                   !strcmp(entry->d_name, state->basename)) {
            char canonical[PATH_MAX];
            if (!realpath(child, canonical)) continue;
            if (!state->matches) {
                state->matches = 1;
                state->match = strdup(canonical);
            } else if (state->match && strcmp(state->match, canonical)) {
                state->matches = 2;
                free(state->match);
                state->match = NULL;
            }
        }
    }
    closedir(stream);
    return 0;
}

static int resolve_artifact(const char *raw, const char *config_directory,
                            const lie_model_config *config, unsigned role,
                            char **out, const char *field, char *error,
                            size_t error_capacity) {
    if (!raw || !*raw) return 0;
    char expanded[PATH_MAX];
    if (expand_variables(raw, expanded, sizeof(expanded), error,
                         error_capacity)) return -1;
    char candidate[PATH_MAX], resolved[PATH_MAX];
    if (expanded[0] == '/') {
        if (!regular_file(expanded, resolved, sizeof(resolved))) {
            *out = strdup(resolved);
            if (*out) return 0;
            lie_config_set_error(error, error_capacity, "out of memory resolving %s", field);
            return -1;
        }
        lie_config_set_error(error, error_capacity, "%s absolute path is not a regular file: %s",
                  field, raw);
        return -1;
    }
    bool basename_only = strchr(expanded, '/') == NULL;
    if (expanded[0] != '/') {
        if (!lie_config_join_path(config_directory, expanded, candidate, sizeof(candidate)) &&
            !regular_file(candidate, resolved, sizeof(resolved))) {
            *out = strdup(resolved);
            if (*out) return 0;
            lie_config_set_error(error, error_capacity, "out of memory resolving %s", field);
            return -1;
        }
        for (size_t i = 0; i < config->root_count[role]; ++i) {
            if (lie_config_join_path(config->roots[role][i], expanded, candidate,
                          sizeof(candidate))) continue;
            if (!regular_file(candidate, resolved, sizeof(resolved))) {
                *out = strdup(resolved);
                if (*out) return 0;
                lie_config_set_error(error, error_capacity, "out of memory resolving %s", field);
                return -1;
            }
        }
    }
    if (config->recursive_search && basename_only) {
        const char *basename = expanded;
        search_state search = {.basename = basename, .error = error,
                               .error_capacity = error_capacity};
        for (size_t i = 0; i < config->root_count[role]; ++i)
            (void)search_directory(&search, config->roots[role][i], 0);
        if (search.matches == 1 && !search.match) {
            lie_config_set_error(error, error_capacity, "out of memory resolving %s", field);
            return -1;
        }
        if (search.depth_limit_reached || search.entry_limit_reached) {
            free(search.match);
            lie_config_set_error(error, error_capacity,
                      "%s recursive search exceeded its safety bound (%s)",
                      field, search.depth_limit_reached ? "depth 32" : "100000 entries");
            return -1;
        }
        if (search.matches == 1 && search.match) {
            *out = search.match;
            return 0;
        }
        free(search.match);
        if (search.matches > 1) {
            lie_config_set_error(error, error_capacity,
                      "%s basename '%s' has multiple matches in recursive roots",
                      field, basename);
            return -1;
        }
    }
    lie_config_set_error(error, error_capacity, "%s '%s' was not found in its configured roots",
              field, raw);
    return -1;
}


int lie_model_config_resolve(lie_model_config *config, lie_core_options *core,
                             char *error, size_t error_capacity) {
    if (!config || !core || !error || !error_capacity) return -1;
    error[0] = '\0';
    lie_model_profile *profile = &config->profile;
    struct artifact {
        char **profile_path;
        const char *effective_path;
        unsigned role;
        const char *name;
        bool required;
    } artifacts[] = {
        {&profile->model_path, core->model_path, 0, "model.path", false},
        {&profile->mtp_path, core->mtp_model_path, 1, "mtp.path",
         profile->mtp_enabled && profile->mtp_path},
        {&profile->vision_path, core->vision_model_path, 2, "vision.path",
         profile->vision_enabled}
    };
    for (size_t i = 0; i < sizeof(artifacts) / sizeof(artifacts[0]); ++i) {
        struct artifact *artifact = &artifacts[i];
        if (artifact->required && !artifact->effective_path) {
            lie_config_set_error(error, error_capacity, "%s is enabled but no path is configured", artifact->name);
            return -1;
        }
        if (!*artifact->profile_path ||
            artifact->effective_path != *artifact->profile_path)
            continue; /* An explicit CLI path replaces this profile value. */
        char *resolved = NULL;
        if (resolve_artifact(*artifact->profile_path, config->config_directory,
                             config, artifact->role, &resolved, artifact->name,
                             error, error_capacity)) return -1;
        free(*artifact->profile_path);
        *artifact->profile_path = resolved;
        if (artifact->role == 0) core->model_path = resolved;
        else if (artifact->role == 1) core->mtp_model_path = resolved;
        else core->vision_model_path = resolved;
    }
    if (profile->mtp_enabled && !profile->mtp_path && !core->mtp_model_path)
        core->mtp_model_path = core->model_path;
    return 0;
}
