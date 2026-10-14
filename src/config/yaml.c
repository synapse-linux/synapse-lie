/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "internal.h"

void lie_config_set_error(char *error, size_t capacity, const char *format, ...) {
    if (!error || !capacity) return;
    va_list args;
    va_start(args, format);
    (void)vsnprintf(error, capacity, format, args);
    va_end(args);
}

int lie_config_join_path(const char *left, const char *right, char *out,
                     size_t capacity) {
    if (!left || !right || !out || !capacity) return -1;
    int written;
    if (right[0] == '/')
        written = snprintf(out, capacity, "%s", right);
    else if (!strcmp(left, ".") || !*left)
        written = snprintf(out, capacity, "%s", right);
    else
        written = snprintf(out, capacity, "%s/%s", left, right);
    return written < 0 || (size_t)written >= capacity ? -1 : 0;
}

int lie_config_canonical_directory(const char *path, char *out, size_t capacity,
                               char *error, size_t error_capacity) {
    char resolved[PATH_MAX];
    struct stat status;
    if (!path || !*path || !realpath(path, resolved) ||
        stat(resolved, &status) || !S_ISDIR(status.st_mode)) {
        lie_config_set_error(error, error_capacity, "configuration directory is not an accessible directory: %s",
                  path ? path : "(null)");
        return -1;
    }
    if (strlen(resolved) >= capacity) {
        lie_config_set_error(error, error_capacity, "configuration directory path is too long");
        return -1;
    }
    memcpy(out, resolved, strlen(resolved) + 1);
    return 0;
}

int lie_config_yaml_open(const char *path, yaml_input *input, char *error,
                     size_t error_capacity) {
    memset(input, 0, sizeof(*input));
    struct stat status;
    if (stat(path, &status) || !S_ISREG(status.st_mode) ||
        status.st_size < 0 || (uint64_t)status.st_size > CONFIG_FILE_LIMIT) {
        lie_config_set_error(error, error_capacity,
                  "YAML file is missing, not regular, or exceeds 1 MiB: %s", path);
        return -1;
    }
    input->file = fopen(path, "rb");
    if (!input->file) {
        lie_config_set_error(error, error_capacity, "cannot open YAML file %s: %s", path,
                  strerror(errno));
        return -1;
    }
    if (!yaml_parser_initialize(&input->parser)) {
        lie_config_set_error(error, error_capacity, "cannot initialize YAML parser");
        fclose(input->file);
        input->file = NULL;
        return -1;
    }
    input->parser_ready = true;
    yaml_parser_set_input_file(&input->parser, input->file);
    if (!yaml_parser_load(&input->parser, &input->document)) {
        lie_config_set_error(error, error_capacity, "%s:%zu:%zu: invalid YAML: %s", path,
                  input->parser.problem_mark.line + 1,
                  input->parser.problem_mark.column + 1,
                  input->parser.problem ? input->parser.problem : "parse error");
        yaml_parser_delete(&input->parser);
        fclose(input->file);
        memset(input, 0, sizeof(*input));
        return -1;
    }
    input->document_ready = true;
    yaml_document_t trailing;
    if (!yaml_parser_load(&input->parser, &trailing)) {
        lie_config_set_error(error, error_capacity, "%s:%zu:%zu: invalid trailing YAML: %s",
                  path, input->parser.problem_mark.line + 1,
                  input->parser.problem_mark.column + 1,
                  input->parser.problem ? input->parser.problem : "parse error");
        lie_config_yaml_close(input);
        return -1;
    }
    bool extra_document = yaml_document_get_root_node(&trailing) != NULL;
    yaml_document_delete(&trailing);
    if (extra_document) {
        lie_config_set_error(error, error_capacity, "%s must contain exactly one YAML document",
                  path);
        lie_config_yaml_close(input);
        return -1;
    }
    return 0;
}

void lie_config_yaml_close(yaml_input *input) {
    if (input->document_ready) yaml_document_delete(&input->document);
    if (input->parser_ready) yaml_parser_delete(&input->parser);
    if (input->file) fclose(input->file);
    memset(input, 0, sizeof(*input));
}

yaml_node_t *lie_config_root_node(yaml_input *input) {
    return yaml_document_get_root_node(&input->document);
}

int lie_config_scalar_copy(yaml_node_t *node, char **out, const char *where,
                       char *error, size_t error_capacity) {
    if (!node || node->type != YAML_SCALAR_NODE) {
        lie_config_set_error(error, error_capacity, "%s must be a YAML scalar", where);
        return -1;
    }
    size_t length = node->data.scalar.length;
    if (length > LIE_CONFIG_PATH_MAX ||
        memchr(node->data.scalar.value, '\0', length)) {
        lie_config_set_error(error, error_capacity, "%s is too long or contains NUL", where);
        return -1;
    }
    char *copy = malloc(length + 1);
    if (!copy) {
        lie_config_set_error(error, error_capacity, "out of memory reading %s", where);
        return -1;
    }
    memcpy(copy, node->data.scalar.value, length);
    copy[length] = '\0';
    *out = copy;
    return 0;
}

static bool scalar_is_null(yaml_node_t *node) {
    if (!node || node->type != YAML_SCALAR_NODE) return false;
    if (node->tag && !strcmp((const char *)node->tag, YAML_NULL_TAG)) return true;
    if (node->data.scalar.style != YAML_PLAIN_SCALAR_STYLE) return false;
    const char *value = (const char *)node->data.scalar.value;
    size_t length = node->data.scalar.length;
    return (length == 4 && !memcmp(value, "null", 4)) ||
           (length == 1 && value[0] == '~');
}

yaml_node_t *lie_config_mapping_value(yaml_document_t *document,
                                  yaml_node_t *mapping, const char *key) {
    if (!mapping || mapping->type != YAML_MAPPING_NODE) return NULL;
    for (yaml_node_pair_t *pair = mapping->data.mapping.pairs.start;
         pair < mapping->data.mapping.pairs.top; ++pair) {
        yaml_node_t *key_node = yaml_document_get_node(document, pair->key);
        if (!key_node || key_node->type != YAML_SCALAR_NODE) continue;
        if (key_node->data.scalar.length == strlen(key) &&
            !memcmp(key_node->data.scalar.value, key,
                    key_node->data.scalar.length))
            return yaml_document_get_node(document, pair->value);
    }
    return NULL;
}

int lie_config_validate_mapping(yaml_document_t *document, yaml_node_t *mapping,
                            const char *const *keys, size_t key_count,
                            const char *where, char *error,
                            size_t error_capacity) {
    if (!mapping || mapping->type != YAML_MAPPING_NODE) {
        lie_config_set_error(error, error_capacity, "%s must be a YAML mapping", where);
        return -1;
    }
    for (yaml_node_pair_t *pair = mapping->data.mapping.pairs.start;
         pair < mapping->data.mapping.pairs.top; ++pair) {
        yaml_node_t *key_node = yaml_document_get_node(document, pair->key);
        if (!key_node || key_node->type != YAML_SCALAR_NODE) {
            lie_config_set_error(error, error_capacity, "%s contains a non-scalar key", where);
            return -1;
        }
        size_t key_len = key_node->data.scalar.length;
        if (key_len > 128 || memchr(key_node->data.scalar.value, '\0', key_len)) {
            lie_config_set_error(error, error_capacity, "%s contains an invalid key", where);
            return -1;
        }
        bool found = false;
        for (size_t i = 0; i < key_count; ++i)
            if (strlen(keys[i]) == key_len &&
                !memcmp(key_node->data.scalar.value, keys[i], key_len))
                found = true;
        if (!found) {
            char name[129];
            memcpy(name, key_node->data.scalar.value, key_len);
            name[key_len] = '\0';
            lie_config_set_error(error, error_capacity, "%s has unknown key '%s'", where,
                      name);
            return -1;
        }
        for (yaml_node_pair_t *prior = mapping->data.mapping.pairs.start;
             prior < pair; ++prior) {
            yaml_node_t *prior_key = yaml_document_get_node(document, prior->key);
            if (prior_key && prior_key->type == YAML_SCALAR_NODE &&
                prior_key->data.scalar.length == key_len &&
                !memcmp(prior_key->data.scalar.value, key_node->data.scalar.value,
                        key_len)) {
                lie_config_set_error(error, error_capacity, "%s repeats key '%.*s'", where,
                          (int)key_len, key_node->data.scalar.value);
                return -1;
            }
        }
    }
    return 0;
}

int lie_config_scalar_string(yaml_document_t *document, yaml_node_t *mapping,
                         const char *key, const char *where, char **out,
                         bool nullable, char *error, size_t error_capacity) {
    yaml_node_t *node = lie_config_mapping_value(document, mapping, key);
    if (!node) return 0;
    if (scalar_is_null(node)) {
        if (!nullable) {
            lie_config_set_error(error, error_capacity, "%s.%s cannot be null", where, key);
            return -1;
        }
        *out = NULL;
        return 1;
    }
    if (lie_config_scalar_copy(node, out, key, error, error_capacity)) return -1;
    return 1;
}

int lie_config_scalar_bool(yaml_document_t *document, yaml_node_t *mapping,
                       const char *key, const char *where, bool *out,
                       bool *was_set, char *error, size_t error_capacity) {
    yaml_node_t *node = lie_config_mapping_value(document, mapping, key);
    if (!node) return 0;
    if (node->type != YAML_SCALAR_NODE || scalar_is_null(node)) {
        lie_config_set_error(error, error_capacity, "%s.%s must be true or false", where, key);
        return -1;
    }
    const char *value = (const char *)node->data.scalar.value;
    size_t length = node->data.scalar.length;
    if (length == 4 && !memcmp(value, "true", 4)) *out = true;
    else if (length == 5 && !memcmp(value, "false", 5)) *out = false;
    else {
        lie_config_set_error(error, error_capacity, "%s.%s must be true or false", where, key);
        return -1;
    }
    if (was_set) *was_set = true;
    return 1;
}

int lie_config_scalar_uint(yaml_document_t *document, yaml_node_t *mapping,
                       const char *key, const char *where, uint64_t maximum,
                       uint64_t *out, bool *was_set, char *error,
                       size_t error_capacity) {
    yaml_node_t *node = lie_config_mapping_value(document, mapping, key);
    if (!node) return 0;
    if (node->type != YAML_SCALAR_NODE || scalar_is_null(node) ||
        !node->data.scalar.length || node->data.scalar.length > 32) {
        lie_config_set_error(error, error_capacity, "%s.%s must be an unsigned integer", where, key);
        return -1;
    }
    char number[33];
    memcpy(number, node->data.scalar.value, node->data.scalar.length);
    number[node->data.scalar.length] = '\0';
    for (size_t i = 0; number[i]; ++i)
        if (number[i] < '0' || number[i] > '9') {
            lie_config_set_error(error, error_capacity, "%s.%s must be an unsigned integer", where, key);
            return -1;
        }
    errno = 0;
    char *end = NULL;
    unsigned long long parsed = strtoull(number, &end, 10);
    if (errno || !end || *end || parsed > maximum) {
        lie_config_set_error(error, error_capacity, "%s.%s is outside its allowed range", where, key);
        return -1;
    }
    *out = (uint64_t)parsed;
    if (was_set) *was_set = true;
    return 1;
}

