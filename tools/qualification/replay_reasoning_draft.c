/* SPDX-License-Identifier: MIT */
/* CPU metadata replay. Receives hash-checked archived physical output paths. */
#include "../../src/reasoning_draft.h"
#include "lie/core.h"
#include "lie/qwen_tokenizer.h"
#include "lie/reasoning.h"
#include <errno.h>
#include <inttypes.h>
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum replay_mode { ADJACENT_OBJECTS, DRAFT_AT_TERMINAL, OPEN_AT_TERMINAL };

static int replay(lie_qwen_tokenizer *tok, const char *path, enum replay_mode mode) {
    struct json_object *ids = json_object_from_file(path);
    if (!ids || !json_object_is_type(ids, json_type_array)) return 1;
    lie_reasoning_format fmt = {.abi_version = LIE_REASONING_FORMAT_ABI, .struct_bytes = sizeof(fmt),
        .supported = 1, .open_text = "<think>\n", .close_marker = "</think>", .close_text = "\n</think>\n\n"};
    lie_reasoning_decoder dec;
    if (!lie_reasoning_decoder_init_format(&dec, true, &fmt)) return 1;
    lie_reasoning_draft *draft = mode == OPEN_AT_TERMINAL ? NULL : lie_reasoning_draft_create();
    if (mode != OPEN_AT_TERMINAL && !draft) return 1;
    /* Vary the alignment of the first eight-token burst. After that each
     * simulated dispatch uses the core's one-token intervention rule. */
    unsigned left[8];
    size_t hit[8] = {0}, scalar[8] = {0};
    for (unsigned i = 0; i < 8; ++i) left[i] = i + 1;
    size_t count = json_object_array_length(ids);
    for (size_t i = 0; i < count && dec.active; ++i) {
        struct json_object *id = json_object_array_get_idx(ids, i);
        if (!json_object_is_type(id, json_type_int)) return 1;
        int64_t value = json_object_get_int64(id);
        if (value < 0 || value > INT32_MAX) return 1;
        char piece[LIE_CORE_TOKEN_BYTES], thought[LIE_CORE_TOKEN_BYTES + LIE_REASONING_MARKER_BYTES];
        size_t n = 0, nt = 0, na = 0;
        lie_error err = {{0}};
        if (lie_qwen_token_text(tok, (int32_t)value, piece, sizeof(piece), &n, &err) != LIE_OK ||
            !lie_reasoning_feed(&dec, piece, n, false, thought, NULL, n + LIE_REASONING_MARKER_BYTES, &nt, &na))
            return 1;
        if (!dec.active) break;
        if (mode == OPEN_AT_TERMINAL) continue;
        lie_reasoning_draft_token(draft, thought, nt);
        for (unsigned phase = 0; phase < 8; ++phase) {
            if (hit[phase] || --left[phase]) continue;
            if (!dec.pending_bytes && lie_reasoning_draft_matched(draft)) hit[phase] = i + 1;
            else if (lie_reasoning_draft_single_step(draft)) {
                left[phase] = 1;
                if (i + 1 < count) ++scalar[phase];
            } else left[phase] = 8;
        }
    }
    bool open = count > 0 && dec.active && !dec.pending_bytes;
    bool ended = open && (mode == OPEN_AT_TERMINAL || lie_reasoning_draft_ended(draft));
    free(draft);
    json_object_put(ids);
    if (mode != ADJACENT_OBJECTS) {
        puts(ended ? "1" : "0");
        return 0;
    }
    for (unsigned i = 0; i < 8; ++i)
        printf("%zu %zu%c", hit[i], scalar[i], i == 7 ? '\n' : ' ');
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    char *end = NULL;
    errno = 0;
    uint64_t logical = strtoull(argv[2], &end, 10);
    if (errno || !end || *end || !logical) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f || fseek(f, 0, SEEK_END)) return 2;
    long n = ftell(f);
    if (n <= 0 || (uint64_t)n > LIE_GGUF_HEADER_LIMIT || fseek(f, 0, SEEK_SET)) return 2;
    void *bytes = malloc((size_t)n);
    if (!bytes || fread(bytes, 1, (size_t)n, f) != (size_t)n || fclose(f)) return 2;
    lie_error err = {{0}};
    lie_gguf_catalog *cat = NULL;
    lie_qwen_tokenizer *tok = NULL;
    if (lie_gguf_catalog_parse(bytes, (size_t)n, logical, &cat, &err) != LIE_OK) return 2;
    free(bytes);
    if (lie_qwen_tokenizer_open(cat, &tok, &err) != LIE_OK) return 2;
    lie_gguf_catalog_close(&cat);
    enum replay_mode mode = ADJACENT_OBJECTS;
    if (!strcmp(argv[3], "--terminal-boundary")) mode = DRAFT_AT_TERMINAL;
    if (!strcmp(argv[3], "--open-at-terminal")) mode = OPEN_AT_TERMINAL;
    int first = mode == ADJACENT_OBJECTS ? 3 : 4;
    if (argc <= first) return 2;
    for (int i = first; i < argc; ++i)
        if (replay(tok, argv[i], mode)) return 1;
    lie_qwen_tokenizer_close(&tok);
    return 0;
}
