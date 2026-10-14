/* SPDX-License-Identifier: MIT */
#ifndef LIE_CONFIG_INTERNAL_H
#define LIE_CONFIG_INTERNAL_H

#include "lie/model_config.h"
#include "lie/executor.h"
#include "lie/mtp.h"
#include "lie/rope.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <pwd.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <yaml.h>

#define CONFIG_FILE_LIMIT (1024u * 1024u)
#define SEARCH_ENTRY_LIMIT 100000u
#define SEARCH_DEPTH_LIMIT 32u

typedef struct {
    yaml_document_t document;
    yaml_parser_t parser;
    FILE *file;
    bool parser_ready;
    bool document_ready;
} yaml_input;

void lie_config_set_error(char *error, size_t capacity, const char *format, ...);
int lie_config_join_path(const char *left, const char *right, char *out, size_t capacity);
int lie_config_canonical_directory(const char *path, char *out, size_t capacity,
                        char *error, size_t error_capacity);
int lie_config_yaml_open(const char *path, yaml_input *input, char *error,
              size_t error_capacity);
void lie_config_yaml_close(yaml_input *input);
yaml_node_t *lie_config_root_node(yaml_input *input);
int lie_config_scalar_copy(yaml_node_t *node, char **out, const char *where,
                char *error, size_t error_capacity);
yaml_node_t *lie_config_mapping_value(yaml_document_t *document, yaml_node_t *mapping,
                           const char *key);
int lie_config_validate_mapping(yaml_document_t *document, yaml_node_t *mapping,
                     const char *const *keys, size_t key_count,
                     const char *where, char *error, size_t error_capacity);
int lie_config_scalar_string(yaml_document_t *document, yaml_node_t *mapping,
                  const char *key, const char *where, char **out,
                  bool nullable, char *error, size_t error_capacity);
int lie_config_scalar_bool(yaml_document_t *document, yaml_node_t *mapping,
                const char *key, const char *where, bool *out,
                bool *was_set, char *error, size_t error_capacity);
int lie_config_scalar_uint(yaml_document_t *document, yaml_node_t *mapping,
                const char *key, const char *where, uint64_t maximum,
                uint64_t *out, bool *was_set, char *error,
                size_t error_capacity);
int lie_config_expand_root(const char *input, const char *config_directory,
                char *out, size_t capacity, char *error,
                size_t error_capacity);
int lie_config_parse_profile(yaml_document_t *document, yaml_node_t *root,
                  const char *selected, lie_model_config *out,
                  char *error, size_t error_capacity);

#endif
