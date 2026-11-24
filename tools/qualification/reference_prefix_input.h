/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_REFERENCE_PREFIX_INPUT_H
#define LIE_QUALIFICATION_REFERENCE_PREFIX_INPUT_H

#include <json-c/json.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Owned diagnostic input only, never model execution. An empty generated
 * prefix is valid; the physical prompt must remain nonempty. The caller owns
 * the returned allocation even when count is zero and always frees it. */
static inline int32_t *lie_reference_input_tokens(json_object *input,
    const char *key, size_t *count, size_t limit, uint32_t vocabulary) {
    if (!input || !key || !count || !limit || !vocabulary ||
        vocabulary > INT32_MAX || limit > SIZE_MAX / sizeof(int32_t)) return NULL;
    const int empty_allowed = !strcmp(key, "prefix_ids");
    if (!empty_allowed && strcmp(key, "prompt_ids")) return NULL;
    json_object *array = NULL;
    if (!json_object_object_get_ex(input, key, &array) ||
        !json_object_is_type(array, json_type_array)) return NULL;
    *count = json_object_array_length(array);
    if ((!*count && !empty_allowed) || *count > limit) return NULL;
    int32_t *tokens = calloc(*count ? *count : 1, sizeof(*tokens));
    if (!tokens) return NULL;
    for (size_t i = 0; i < *count; ++i) {
        json_object *token = json_object_array_get_idx(array, i);
        if (!json_object_is_type(token, json_type_int) ||
            json_object_get_int64(token) < 0 ||
            json_object_get_int64(token) >= vocabulary) {
            free(tokens);
            return NULL;
        }
        tokens[i] = (int32_t)json_object_get_int64(token);
    }
    return tokens;
}

#endif
