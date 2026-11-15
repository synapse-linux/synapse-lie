/* SPDX-License-Identifier: MIT */
/* Parser/ownership checks only. No neural backend is linked or called. */
#include "../../tools/qualification/reference_prefix_input.h"
#include <assert.h>
#include <stdio.h>

static void accepts(const char *text, const char *key, size_t expected) {
    json_object *input = json_tokener_parse(text);
    assert(input);
    size_t count = SIZE_MAX;
    int32_t *tokens = lie_reference_input_tokens(input, key, &count, 8, 100);
    assert(tokens && count == expected);
    if (count) assert(tokens[0] == 1);
    free(tokens);
    json_object_put(input);
}

static void refuses(const char *text, const char *key) {
    json_object *input = json_tokener_parse(text);
    assert(input);
    size_t count = 0;
    assert(!lie_reference_input_tokens(input, key, &count, 8, 100));
    json_object_put(input);
}

int main(int argc, char **argv) {
    assert(argc == 1 || argc == 2);
    accepts("{\"prompt_ids\":[1,99]}", "prompt_ids", 2);
    accepts("{\"prefix_ids\":[1]}", "prefix_ids", 1);
    accepts("{\"prefix_ids\":[]}", "prefix_ids", 0);
    refuses("{\"prompt_ids\":[]}", "prompt_ids");
    refuses("{}", "prefix_ids");
    refuses("{\"prefix_ids\":null}", "prefix_ids");
    refuses("{\"prefix_ids\":{}}", "prefix_ids");
    refuses("{\"prefix_ids\":[1.0]}", "prefix_ids");
    refuses("{\"prefix_ids\":[true]}", "prefix_ids");
    refuses("{\"prefix_ids\":[-1]}", "prefix_ids");
    refuses("{\"prefix_ids\":[100]}", "prefix_ids");
    refuses("{\"prefix_ids\":[9223372036854775807]}", "prefix_ids");
    refuses("{\"prefix_ids\":[1,1,1,1,1,1,1,1,1]}", "prefix_ids");
    refuses("{\"other\":[1]}", "other");
    json_object *empty = json_tokener_parse("{\"prefix_ids\":[]}");
    assert(empty);
    size_t count = 0;
    assert(!lie_reference_input_tokens(NULL, "prefix_ids", &count, 8, 100));
    assert(!lie_reference_input_tokens(empty, NULL, &count, 8, 100));
    assert(!lie_reference_input_tokens(empty, "prefix_ids", NULL, 8, 100));
    assert(!lie_reference_input_tokens(empty, "prefix_ids", &count, 0, 100));
    assert(!lie_reference_input_tokens(empty, "prefix_ids", &count, 8, 0));
    assert(!lie_reference_input_tokens(empty, "prefix_ids", &count, SIZE_MAX, 100));
    json_object_put(empty);
    if (argc == 2) {
        json_object *actual = json_object_from_file(argv[1]);
        assert(actual);
        size_t prompts = 0, prefixes = SIZE_MAX;
        int32_t *prompt = lie_reference_input_tokens(actual, "prompt_ids", &prompts, 262144, 248320);
        int32_t *prefix = lie_reference_input_tokens(actual, "prefix_ids", &prefixes, 262144, 248320);
        assert(prompt && prefix && prompts == 31184 && prefixes == 0);
        free(prompt);
        free(prefix);
        json_object_put(actual);
    }
    puts("{\"passed\":true,\"classification\":\"HOST-PARSER-NOT-INFERENCE\"}");
    return 0;
}
