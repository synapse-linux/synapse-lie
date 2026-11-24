/* SPDX-License-Identifier: MIT */
/* Independent C17 implementation of the pinned V4.1 JoyAI/GPT-2 tokenizer
 * contract. Behavior was source-reviewed against Gufo f783fedb (MIT); no
 * upstream tokenizer code is copied into this file. */
#include "lie/deepseek41_tokenizer.h"
#include "byte_bpe.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const unsigned char *data; size_t bytes; } token_view;
struct lie_deepseek41_tokenizer {
    uint32_t count;
    uint32_t special[LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT];
    uint32_t byte_ids[256];
    uint16_t decoded_byte[324];
    size_t index_capacity, merge_capacity;
    token_view *tokens;
    unsigned char *token_data;
    uint32_t *index; /* id + 1; zero is empty */
    lie_byte_bpe_merge *merges; /* rank zero is empty */
};

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}
static int add_budget(uint64_t *total, uint64_t count, uint64_t size) {
    if (size && count > UINT64_MAX / size) return 0;
    uint64_t bytes = count * size;
    if (bytes > UINT64_MAX - *total) return 0;
    *total += bytes;
    return 1;
}
static int pow2_capacity(uint64_t count, size_t *out) {
    if (!out || count > SIZE_MAX / 2u) return 0;
    uint64_t wanted = count ? count * 2u : 2u;
    size_t capacity = 8u;
    while ((uint64_t)capacity < wanted) {
        if (capacity > SIZE_MAX / 2u) return 0;
        capacity *= 2u;
    }
    *out = capacity;
    return 1;
}
static uint64_t hash_bytes(const unsigned char *data, size_t bytes) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < bytes; ++i)
        hash = (hash ^ data[i]) * UINT64_C(1099511628211);
    return hash;
}
static uint64_t hash_concat(const unsigned char *a, size_t a_bytes,
                            const unsigned char *b, size_t b_bytes) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < a_bytes; ++i)
        hash = (hash ^ a[i]) * UINT64_C(1099511628211);
    for (size_t i = 0; i < b_bytes; ++i)
        hash = (hash ^ b[i]) * UINT64_C(1099511628211);
    return hash;
}
static int metadata_string_matches(const lie_gguf_file *file, const char *key,
                                   const char *expected) {
    const char *value = NULL;
    size_t bytes = 0;
    lie_error ignored = {{0}};
    return lie_gguf_metadata_string(file, key, &value, &bytes, &ignored) == LIE_OK &&
        bytes == strlen(expected) && !memcmp(value, expected, bytes);
}
static lie_status metadata_string_array_count(const lie_gguf_file *file,
        const char *key, uint64_t *count, lie_error *error) {
    size_t index = lie_gguf_metadata_find(file, key);
    if (index == SIZE_MAX)
        return fail(error, LIE_INVALID, "Required DeepSeek V4.1 tokenizer array is absent");
    uint32_t type = 0, element_type = 0;
    lie_status status = lie_gguf_metadata_type(file, index, &type, &element_type,
        count, error);
    if (status != LIE_OK) return status;
    if (type != LIE_GGUF_ARRAY || element_type != LIE_GGUF_STRING)
        return fail(error, LIE_INVALID, "DeepSeek V4.1 tokenizer metadata is not a string array");
    return LIE_OK;
}
static uint32_t lookup(const lie_deepseek41_tokenizer *tokenizer,
                       const unsigned char *data, size_t bytes) {
    if (!tokenizer || !data || !tokenizer->index_capacity) return UINT32_MAX;
    size_t slot = (size_t)hash_bytes(data, bytes) & (tokenizer->index_capacity - 1u);
    while (tokenizer->index[slot]) {
        uint32_t id = tokenizer->index[slot] - 1u;
        const token_view *token = tokenizer->tokens + id;
        if (token->bytes == bytes && !memcmp(token->data, data, bytes)) return id;
        slot = (slot + 1u) & (tokenizer->index_capacity - 1u);
    }
    return UINT32_MAX;
}
static uint32_t lookup_concat(const lie_deepseek41_tokenizer *tokenizer,
        const unsigned char *a, size_t a_bytes,
        const unsigned char *b, size_t b_bytes) {
    if (a_bytes > SIZE_MAX - b_bytes) return UINT32_MAX;
    const size_t bytes = a_bytes + b_bytes;
    size_t slot = (size_t)hash_concat(a, a_bytes, b, b_bytes) &
        (tokenizer->index_capacity - 1u);
    while (tokenizer->index[slot]) {
        uint32_t id = tokenizer->index[slot] - 1u;
        const token_view *token = tokenizer->tokens + id;
        if (token->bytes == bytes &&
            !memcmp(token->data, a, a_bytes) &&
            !memcmp(token->data + a_bytes, b, b_bytes)) return id;
        slot = (slot + 1u) & (tokenizer->index_capacity - 1u);
    }
    return UINT32_MAX;
}
static void insert_merge(lie_deepseek41_tokenizer *tokenizer,
                         uint64_t key, uint32_t rank, uint32_t result) {
    size_t slot = lie_byte_bpe_pair_slot(key, tokenizer->merge_capacity);
    while (tokenizer->merges[slot].rank && tokenizer->merges[slot].key != key)
        slot = (slot + 1u) & (tokenizer->merge_capacity - 1u);
    tokenizer->merges[slot] = (lie_byte_bpe_merge){key, rank, result};
}
static int visible_byte(unsigned byte) {
    return (byte >= 33u && byte <= 126u) ||
           (byte >= 161u && byte <= 172u) || byte >= 174u;
}
static uint32_t byte_codepoint(unsigned byte) {
    if (visible_byte(byte)) return byte;
    uint32_t ordinal = 0;
    for (unsigned prior = 0; prior < byte; ++prior)
        if (!visible_byte(prior)) ++ordinal;
    return 256u + ordinal;
}
static size_t encode_codepoint(uint32_t cp, unsigned char out[4]) {
    if (cp <= 0x7fu) { out[0] = (unsigned char)cp; return 1; }
    if (cp <= 0x7ffu) {
        out[0] = (unsigned char)(0xc0u | (cp >> 6));
        out[1] = (unsigned char)(0x80u | (cp & 0x3fu));
        return 2;
    }
    if (cp <= 0xffffu) {
        out[0] = (unsigned char)(0xe0u | (cp >> 12));
        out[1] = (unsigned char)(0x80u | ((cp >> 6) & 0x3fu));
        out[2] = (unsigned char)(0x80u | (cp & 0x3fu));
        return 3;
    }
    out[0] = (unsigned char)(0xf0u | (cp >> 18));
    out[1] = (unsigned char)(0x80u | ((cp >> 12) & 0x3fu));
    out[2] = (unsigned char)(0x80u | ((cp >> 6) & 0x3fu));
    out[3] = (unsigned char)(0x80u | (cp & 0x3fu));
    return 4;
}
static void destroy(lie_deepseek41_tokenizer *tokenizer) {
    if (!tokenizer) return;
    free(tokenizer->token_data);
    free(tokenizer->tokens);
    free(tokenizer->index);
    free(tokenizer->merges);
    free(tokenizer);
}
void lie_deepseek41_tokenizer_close(lie_deepseek41_tokenizer **ptr) {
    if (!ptr || !*ptr) return;
    lie_deepseek41_tokenizer *tokenizer = *ptr;
    *ptr = NULL;
    destroy(tokenizer);
}

lie_status lie_deepseek41_tokenizer_open(const lie_gguf_file *file,
        uint32_t expected_vocabulary, uint64_t memory_budget,
        lie_deepseek41_tokenizer **out, lie_error *error) {
    static const char *const special_names[LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT] = {
        "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>",
        "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜", "<｜System｜>"
    };
    if (error) error->message[0] = 0;
    if (!file || !out || *out || !memory_budget ||
        expected_vocabulary < 263u || expected_vocabulary > 1000000u)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 tokenizer arguments");
    lie_status status = lie_gguf_file_check(file, error);
    if (status != LIE_OK) return status;
    if (!metadata_string_matches(file, "tokenizer.ggml.model", "gpt2") ||
        !metadata_string_matches(file, "tokenizer.ggml.pre", "joyai-llm"))
        return fail(error, LIE_UNSUPPORTED, "Unsupported DeepSeek V4.1 tokenizer profile");

    uint64_t token_count = 0, merge_count = 0;
    status = metadata_string_array_count(file, "tokenizer.ggml.tokens", &token_count, error);
    if (status != LIE_OK) return status;
    status = metadata_string_array_count(file, "tokenizer.ggml.merges", &merge_count, error);
    if (status != LIE_OK) return status;
    if (token_count != expected_vocabulary || !token_count || merge_count > 1000000u)
        return fail(error, LIE_INVALID, "Malformed DeepSeek V4.1 tokenizer array counts");

    size_t index_capacity = 0, merge_capacity = 0;
    if (!pow2_capacity(expected_vocabulary, &index_capacity) ||
        !pow2_capacity(merge_count, &merge_capacity))
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 tokenizer table size overflows");
    uint64_t bytes = sizeof(lie_deepseek41_tokenizer);
    if (!add_budget(&bytes, expected_vocabulary, sizeof(token_view)) ||
        !add_budget(&bytes, index_capacity, sizeof(uint32_t)) ||
        !add_budget(&bytes, merge_capacity, sizeof(lie_byte_bpe_merge)) ||
        !add_budget(&bytes, expected_vocabulary, sizeof(lie_gguf_string)) ||
        !add_budget(&bytes, merge_count, sizeof(lie_gguf_string)) ||
        bytes > memory_budget)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 tokenizer exceeds its metadata budget");

    lie_gguf_string *token_strings = calloc(expected_vocabulary, sizeof(*token_strings));
    lie_gguf_string *merge_strings = merge_count ?
        calloc((size_t)merge_count, sizeof(*merge_strings)) : NULL;
    if (!token_strings || (merge_count && !merge_strings)) {
        free(token_strings); free(merge_strings);
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 tokenizer views");
    }
    size_t actual = 0;
    status = lie_gguf_metadata_array_strings(file, "tokenizer.ggml.tokens",
        token_strings, expected_vocabulary, &actual, error);
    if (status != LIE_OK || actual != expected_vocabulary) {
        free(token_strings); free(merge_strings);
        return status != LIE_OK ? status :
            fail(error, LIE_INVALID, "DeepSeek V4.1 token array count changed");
    }
    actual = 0;
    status = lie_gguf_metadata_array_strings(file, "tokenizer.ggml.merges",
        merge_strings, (size_t)merge_count, &actual, error);
    if (status != LIE_OK || actual != merge_count) {
        free(token_strings); free(merge_strings);
        return status != LIE_OK ? status :
            fail(error, LIE_INVALID, "DeepSeek V4.1 merge array count changed");
    }
    size_t token_data_bytes = 0;
    for (uint32_t i = 0; i < expected_vocabulary; ++i) {
        if (!token_strings[i].data || !token_strings[i].bytes || token_strings[i].bytes > 65536u ||
            token_strings[i].bytes > SIZE_MAX - token_data_bytes) {
            free(token_strings); free(merge_strings);
            return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 token spelling extent");
        }
        token_data_bytes += token_strings[i].bytes;
    }
    if (!add_budget(&bytes, token_data_bytes, 1u) || bytes > memory_budget) {
        free(token_strings); free(merge_strings);
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 tokenizer exceeds its metadata budget");
    }

    lie_deepseek41_tokenizer *tokenizer = calloc(1, sizeof(*tokenizer));
    if (!tokenizer) {
        free(token_strings); free(merge_strings);
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 tokenizer owner");
    }
    tokenizer->count = expected_vocabulary;
    tokenizer->index_capacity = index_capacity;
    tokenizer->merge_capacity = merge_capacity;
    tokenizer->tokens = calloc(expected_vocabulary, sizeof(*tokenizer->tokens));
    tokenizer->token_data = malloc(token_data_bytes);
    tokenizer->index = calloc(index_capacity, sizeof(*tokenizer->index));
    tokenizer->merges = calloc(merge_capacity, sizeof(*tokenizer->merges));
    if (!tokenizer->tokens || !tokenizer->token_data || !tokenizer->index || !tokenizer->merges) {
        free(token_strings); free(merge_strings); destroy(tokenizer);
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 tokenizer tables");
    }
    size_t token_offset = 0;
    for (uint32_t i = 0; i < expected_vocabulary; ++i) {
        token_view *token = tokenizer->tokens + i;
        token->data = tokenizer->token_data + token_offset;
        token->bytes = token_strings[i].bytes;
        memcpy((unsigned char *)token->data, token_strings[i].data, token->bytes);
        token_offset += token->bytes;
        size_t slot = (size_t)hash_bytes(token->data, token->bytes) & (index_capacity - 1u);
        while (tokenizer->index[slot]) {
            uint32_t prior = tokenizer->index[slot] - 1u;
            if (tokenizer->tokens[prior].bytes == token->bytes &&
                !memcmp(tokenizer->tokens[prior].data, token->data, token->bytes)) {
                free(token_strings); free(merge_strings); destroy(tokenizer);
                return fail(error, LIE_INVALID, "Duplicate DeepSeek V4.1 vocabulary spelling");
            }
            slot = (slot + 1u) & (index_capacity - 1u);
        }
        tokenizer->index[slot] = i + 1u;
    }
    free(token_strings);

    for (unsigned special = 0; special < LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT; ++special) {
        uint32_t id = lookup(tokenizer, (const unsigned char *)special_names[special],
                             strlen(special_names[special]));
        if (id == UINT32_MAX) {
            free(merge_strings); destroy(tokenizer);
            return fail(error, LIE_INVALID, "Missing required DeepSeek V4.1 control token");
        }
        tokenizer->special[special] = id;
    }
    for (size_t cp = 0; cp < sizeof(tokenizer->decoded_byte) / sizeof(tokenizer->decoded_byte[0]); ++cp)
        tokenizer->decoded_byte[cp] = UINT16_MAX;
    for (unsigned byte = 0; byte < 256; ++byte) {
        unsigned char spelling[4];
        size_t length = encode_codepoint(byte_codepoint(byte), spelling);
        uint32_t id = lookup(tokenizer, spelling, length);
        if (id == UINT32_MAX) {
            free(merge_strings); destroy(tokenizer);
            return fail(error, LIE_INVALID, "DeepSeek V4.1 vocabulary lacks a GPT-2 byte token");
        }
        tokenizer->byte_ids[byte] = id;
        uint32_t cp = byte_codepoint(byte);
        if (cp < sizeof(tokenizer->decoded_byte) / sizeof(tokenizer->decoded_byte[0]))
            tokenizer->decoded_byte[cp] = (uint16_t)byte;
    }
    for (uint32_t rank = 0; rank < (uint32_t)merge_count; ++rank) {
        const lie_gguf_string merge = merge_strings[rank];
        if (!merge.data || !merge.bytes) continue;
        const char *space = memchr(merge.data, ' ', merge.bytes);
        if (!space || space == merge.data || space == merge.data + merge.bytes - 1u) continue;
        size_t left_bytes = (size_t)(space - merge.data);
        size_t right_bytes = merge.bytes - left_bytes - 1u;
        uint32_t left = lookup(tokenizer, (const unsigned char *)merge.data, left_bytes);
        uint32_t right = lookup(tokenizer, (const unsigned char *)space + 1u, right_bytes);
        if (left == UINT32_MAX || right == UINT32_MAX) continue;
        uint32_t result = lookup_concat(tokenizer,
            tokenizer->tokens[left].data, tokenizer->tokens[left].bytes,
            tokenizer->tokens[right].data, tokenizer->tokens[right].bytes);
        if (result == UINT32_MAX) {
            free(merge_strings); destroy(tokenizer);
            return fail(error, LIE_INVALID, "DeepSeek V4.1 merge result is absent from its vocabulary");
        }
        uint64_t key = ((uint64_t)left << 32) | right;
        insert_merge(tokenizer, key, rank + 1u, result);
    }
    free(merge_strings);
    status = lie_gguf_file_check(file, error);
    if (status != LIE_OK) {
        destroy(tokenizer);
        return status;
    }
    *out = tokenizer;
    return LIE_OK;
}

uint32_t lie_deepseek41_tokenizer_vocab_size(const lie_deepseek41_tokenizer *tokenizer) {
    return tokenizer ? tokenizer->count : 0;
}
int32_t lie_deepseek41_tokenizer_special_id(const lie_deepseek41_tokenizer *tokenizer,
        lie_deepseek41_special_token kind) {
    if (!tokenizer || kind < 0 || kind >= LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT) return -1;
    return (int32_t)tokenizer->special[kind];
}
int32_t lie_deepseek41_tokenizer_eos_id(const lie_deepseek41_tokenizer *tokenizer) {
    return lie_deepseek41_tokenizer_special_id(tokenizer, LIE_DEEPSEEK41_TOKEN_EOS);
}
bool lie_deepseek41_tokenizer_is_stop(const lie_deepseek41_tokenizer *tokenizer, int32_t id) {
    return tokenizer && id >= 0 && (uint32_t)id == tokenizer->special[LIE_DEEPSEEK41_TOKEN_EOS];
}
bool lie_deepseek41_tokenizer_is_control(const lie_deepseek41_tokenizer *tokenizer, int32_t id) {
    if (!tokenizer || id < 0 || (uint32_t)id >= tokenizer->count) return false;
    for (unsigned i = 0; i < LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT; ++i)
        if ((uint32_t)id == tokenizer->special[i]) return true;
    return false;
}

static int utf8_length(unsigned char byte) {
    if (byte < 0x80u) return 1;
    if ((byte & 0xe0u) == 0xc0u) return 2;
    if ((byte & 0xf0u) == 0xe0u) return 3;
    if ((byte & 0xf8u) == 0xf0u) return 4;
    return 1;
}
static size_t next_utf8(const unsigned char *text, size_t bytes, size_t position) {
    int length = utf8_length(text[position]);
    if ((size_t)length > bytes - position) length = 1;
    return position + (size_t)length;
}
static uint32_t peek_utf8(const unsigned char *text, size_t bytes,
                          size_t position, size_t *next) {
    unsigned char c = text[position];
    int length = utf8_length(c);
    if ((size_t)length > bytes - position) length = 1;
    *next = position + (size_t)length;
    if (length == 1) return c;
    if (length == 2) return ((uint32_t)(c & 0x1fu) << 6) | (text[position+1] & 0x3fu);
    if (length == 3) return ((uint32_t)(c & 0x0fu) << 12) |
        ((uint32_t)(text[position+1] & 0x3fu) << 6) | (text[position+2] & 0x3fu);
    return ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(text[position+1] & 0x3fu) << 12) |
        ((uint32_t)(text[position+2] & 0x3fu) << 6) | (text[position+3] & 0x3fu);
}
static int ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static int ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}
static int ascii_newline(unsigned char c) { return c == '\n' || c == '\r'; }
static int joyai_punctuation(unsigned char c) {
    return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
           (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
}
static int joyai_cjk(uint32_t cp) {
    return (cp >= 0x4e00u && cp <= 0x9fa5u) ||
           (cp >= 0x3040u && cp <= 0x309fu) ||
           (cp >= 0x30a0u && cp <= 0x30ffu);
}
static int joyai_letter(const unsigned char *text, size_t bytes, size_t position) {
    (void)bytes;
    return text[position] >= 128u || ascii_alpha(text[position]);
}
static int joyai_cjk_at(const unsigned char *text, size_t bytes, size_t position) {
    if (text[position] < 128u) return 0;
    size_t next;
    return joyai_cjk(peek_utf8(text, bytes, position, &next));
}
static size_t consume_letters(const unsigned char *text, size_t bytes, size_t position) {
    while (position < bytes && joyai_letter(text, bytes, position))
        position = next_utf8(text, bytes, position);
    return position;
}
static lie_status reserve_ids(int32_t **ids, size_t *capacity,
        size_t used, size_t add) {
    if (add > SIZE_MAX - used || used + add > SIZE_MAX / sizeof(**ids))
        return LIE_RESOURCE_LIMIT;
    size_t need = used + add;
    if (need <= *capacity) return LIE_OK;
    size_t next = *capacity ? *capacity : 16u;
    while (next < need) {
        if (next > SIZE_MAX / (2u * sizeof(**ids))) { next = need; break; }
        next *= 2u;
    }
    int32_t *grown = realloc(*ids, next * sizeof(**ids));
    if (!grown) return LIE_RESOURCE_LIMIT;
    *ids = grown;
    *capacity = next;
    return LIE_OK;
}
static lie_status emit_piece(const lie_deepseek41_tokenizer *tokenizer,
        const unsigned char *text, size_t bytes,
        int32_t **ids, size_t *capacity, size_t *used) {
    if (!bytes) return LIE_OK;
    if (bytes > LIE_DEEPSEEK41_TOKENIZER_MAX_PIECE_BYTES)
        return LIE_RESOURCE_LIMIT;
    lie_status status = reserve_ids(ids, capacity, *used, bytes);
    if (status != LIE_OK) return status;
    return lie_byte_bpe_piece(tokenizer->byte_ids, tokenizer->merges,
        tokenizer->merge_capacity, text, bytes, *ids, used);
}
static lie_status ordinary(const lie_deepseek41_tokenizer *tokenizer,
        const unsigned char *text, size_t bytes,
        int32_t **ids, size_t *capacity, size_t *used) {
    size_t position = 0;
    while (position < bytes) {
        size_t start = position;
        unsigned char c = text[position];
        if (ascii_digit(c)) {
            unsigned digits = 0;
            while (position < bytes && ascii_digit(text[position]) && digits < 3u) {
                ++position; ++digits;
            }
        } else if (joyai_cjk_at(text, bytes, position)) {
            do { position = next_utf8(text, bytes, position); }
            while (position < bytes && joyai_cjk_at(text, bytes, position));
        } else if (joyai_punctuation(c) && position + 1u < bytes &&
                   ascii_alpha(text[position+1u])) {
            ++position;
            while (position < bytes && ascii_alpha(text[position])) ++position;
        } else if (joyai_letter(text, bytes, position)) {
            position = consume_letters(text, bytes, position);
        } else if (!ascii_newline(c) && !joyai_punctuation(c) &&
                   position + 1u < bytes && joyai_letter(text, bytes, position+1u)) {
            ++position;
            position = consume_letters(text, bytes, position);
        } else if (c == ' ' && position + 1u < bytes && joyai_punctuation(text[position+1u])) {
            ++position;
            while (position < bytes && joyai_punctuation(text[position])) ++position;
            while (position < bytes && ascii_newline(text[position])) ++position;
        } else if (joyai_punctuation(c)) {
            while (position < bytes && joyai_punctuation(text[position])) ++position;
            while (position < bytes && ascii_newline(text[position])) ++position;
        } else if (ascii_space(c)) {
            size_t scan = position, last_newline_end = 0;
            while (scan < bytes && ascii_space(text[scan])) {
                unsigned char space = text[scan++];
                if (ascii_newline(space)) last_newline_end = scan;
            }
            if (last_newline_end) position = last_newline_end;
            else if (scan < bytes && scan > position + 1u &&
                    (joyai_letter(text, bytes, scan) || joyai_punctuation(text[scan])))
                position = scan - 1u;
            else position = scan;
        } else {
            position = next_utf8(text, bytes, position);
        }
        if (position == start) position = next_utf8(text, bytes, position);
        lie_status status = emit_piece(tokenizer, text + start, position - start,
            ids, capacity, used);
        if (status != LIE_OK) return status;
    }
    return LIE_OK;
}
static size_t find_special(const unsigned char *text, size_t bytes,
        const token_view *token, size_t start) {
    if (start > bytes || token->bytes > bytes - start) return SIZE_MAX;
    size_t last = bytes - token->bytes;
    while (start <= last) {
        const unsigned char *found = memchr(text + start, token->data[0], last - start + 1u);
        if (!found) return SIZE_MAX;
        start = (size_t)(found - text);
        if (!memcmp(found, token->data, token->bytes)) return start;
        ++start;
    }
    return SIZE_MAX;
}
static lie_status tokenize_owned(const lie_deepseek41_tokenizer *tokenizer,
        const unsigned char *text, size_t bytes, int special,
        int32_t **out, size_t *out_count) {
    int32_t *ids = NULL;
    size_t capacity = 0, used = 0, position = 0;
    lie_status status = LIE_OK;
    if (!special) {
        status = ordinary(tokenizer, text, bytes, &ids, &capacity, &used);
    } else {
        size_t occurrence[LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT];
        for (unsigned i = 0; i < LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT; ++i)
            occurrence[i] = find_special(text, bytes,
                tokenizer->tokens + tokenizer->special[i], 0);
        while (position < bytes) {
            size_t next = SIZE_MAX, length = 0;
            unsigned best = 0;
            for (unsigned i = 0; i < LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT; ++i) {
                const token_view *token = tokenizer->tokens + tokenizer->special[i];
                if (occurrence[i] != SIZE_MAX && occurrence[i] < position)
                    occurrence[i] = find_special(text, bytes, token, position);
                if (occurrence[i] != SIZE_MAX &&
                    (next == SIZE_MAX || occurrence[i] < next ||
                     (occurrence[i] == next && token->bytes > length))) {
                    next = occurrence[i]; length = token->bytes; best = i;
                }
            }
            if (next == SIZE_MAX) {
                status = ordinary(tokenizer, text + position, bytes - position,
                    &ids, &capacity, &used);
                position = bytes;
                break;
            }
            if (next > position) {
                status = ordinary(tokenizer, text + position, next - position,
                    &ids, &capacity, &used);
                if (status != LIE_OK) break;
            }
            status = reserve_ids(&ids, &capacity, used, 1u);
            if (status != LIE_OK) break;
            ids[used++] = (int32_t)tokenizer->special[best];
            position = next + length;
        }
    }
    if (status != LIE_OK) { free(ids); return status; }
    *out = ids; *out_count = used;
    return LIE_OK;
}
lie_status lie_deepseek41_tokenize(const lie_deepseek41_tokenizer *tokenizer,
        const char *text, size_t bytes, int special, int32_t *out,
        size_t capacity, size_t *required, lie_error *error) {
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!text && bytes) || (!out && capacity) ||
        (special != 0 && special != 1))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 tokenizer input");
    if (bytes > LIE_DEEPSEEK41_TOKENIZER_MAX_INPUT_BYTES)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 tokenizer input exceeds 32 MiB");
    if (!bytes) return LIE_OK;
    int32_t *ids = NULL;
    size_t count = 0;
    lie_status status = tokenize_owned(tokenizer, (const unsigned char *)text,
        bytes, special, &ids, &count);
    if (status != LIE_OK)
        return fail(error, status, status == LIE_RESOURCE_LIMIT ?
            "DeepSeek V4.1 tokenizer scratch exceeds its bound" :
            "Cannot tokenize DeepSeek V4.1 input");
    *required = count;
    if (count > capacity) status = LIE_BUFFER_SMALL;
    else if (count) memcpy(out, ids, count * sizeof(*ids));
    free(ids);
    return status == LIE_OK ? status :
        fail(error, status, "DeepSeek V4.1 token destination is too small");
}
lie_status lie_deepseek41_tokenize_alloc(const lie_deepseek41_tokenizer *tokenizer,
        const char *text, size_t bytes, int special, int32_t **out,
        size_t *count, lie_error *error) {
    if (error) error->message[0] = 0;
    if (count) *count = 0;
    if (!tokenizer || !out || *out || !count || (!text && bytes) ||
        (special != 0 && special != 1))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 token allocation arguments");
    if (bytes > LIE_DEEPSEEK41_TOKENIZER_MAX_INPUT_BYTES)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 tokenizer input exceeds 32 MiB");
    if (!bytes) return LIE_OK;
    lie_status status = tokenize_owned(tokenizer, (const unsigned char *)text,
        bytes, special, out, count);
    return status == LIE_OK ? status : fail(error, status,
        status == LIE_RESOURCE_LIMIT ? "DeepSeek V4.1 tokenizer scratch exceeds its bound" :
        "Cannot tokenize DeepSeek V4.1 input");
}
lie_status lie_deepseek41_tokenize_chat_prompt(const lie_deepseek41_tokenizer *tokenizer,
        const char *system, size_t system_bytes, const char *user, size_t user_bytes,
        int32_t *out, size_t capacity, size_t *required, lie_error *error) {
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!out && capacity) ||
        (!system && system_bytes) || (!user && user_bytes))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 chat prompt arguments");
    if (system_bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES ||
        user_bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES - system_bytes)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat prompt exceeds 8 MiB");

    int32_t *system_ids = NULL, *user_ids = NULL;
    size_t system_count = 0, user_count = 0;
    lie_status status = lie_deepseek41_tokenize_alloc(tokenizer, system,
        system_bytes, 0, &system_ids, &system_count, error);
    if (status != LIE_OK) return status;
    status = lie_deepseek41_tokenize_alloc(tokenizer, user, user_bytes, 0,
        &user_ids, &user_count, error);
    if (status != LIE_OK) {
        lie_deepseek41_token_ids_free(&system_ids);
        return status;
    }
    if (user_count > SIZE_MAX - 4u ||
        system_count > SIZE_MAX - 4u - user_count ||
        system_count + user_count + 4u > SIZE_MAX / sizeof(*out)) {
        lie_deepseek41_token_ids_free(&system_ids);
        lie_deepseek41_token_ids_free(&user_ids);
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat token count overflows");
    }
    const size_t count = system_count + user_count + 4u;
    *required = count;
    if (count > capacity) {
        lie_deepseek41_token_ids_free(&system_ids);
        lie_deepseek41_token_ids_free(&user_ids);
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 chat prompt destination is too small");
    }
    size_t position = 0;
    out[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_BOS];
    if (system_count) {
        memcpy(out + position, system_ids, system_count * sizeof(*out));
        position += system_count;
    }
    out[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_USER];
    if (user_count) {
        memcpy(out + position, user_ids, user_count * sizeof(*out));
        position += user_count;
    }
    out[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_ASSISTANT];
    out[position] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_THINK_END];
    lie_deepseek41_token_ids_free(&system_ids);
    lie_deepseek41_token_ids_free(&user_ids);
    return LIE_OK;
}

lie_status lie_deepseek41_tokenize_chat_message(const lie_deepseek41_tokenizer *tokenizer,
        lie_deepseek41_chat_role role, const char *content, size_t content_bytes,
        int32_t *out, size_t capacity, size_t *required, lie_error *error) {
    static const char tool_prefix[] = "Tool: ";
    static const char think_start[] = "<think>";
    static const char think_end[] = "</think>";
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!out && capacity) || (!content && content_bytes) ||
        role < LIE_DEEPSEEK41_CHAT_SYSTEM || role > LIE_DEEPSEEK41_CHAT_FUNCTION)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 chat message arguments");
    if (content_bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat message exceeds 8 MiB");

    size_t marker_count = 0;
    int32_t marker_first = -1, marker_second = -1;
    int has_tool_prefix = role == LIE_DEEPSEEK41_CHAT_TOOL ||
        role == LIE_DEEPSEEK41_CHAT_FUNCTION;
    if (role == LIE_DEEPSEEK41_CHAT_USER || has_tool_prefix) {
        marker_count = 1u;
        marker_first = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_USER];
    } else if (role == LIE_DEEPSEEK41_CHAT_ASSISTANT) {
        marker_count = 1u;
        marker_first = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_ASSISTANT];
        const int already_thinking = (content_bytes >= sizeof(think_start)-1u &&
            !memcmp(content, think_start, sizeof(think_start)-1u)) ||
            (content_bytes >= sizeof(think_end)-1u &&
            !memcmp(content, think_end, sizeof(think_end)-1u));
        if (!already_thinking) {
            marker_count++;
            marker_second = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_THINK_END];
        }
    }

    int32_t *prefix_ids = NULL, *content_ids = NULL;
    size_t prefix_count = 0, content_count = 0;
    lie_status status = LIE_OK;
    if (has_tool_prefix) {
        status = lie_deepseek41_tokenize_alloc(tokenizer, tool_prefix,
            sizeof(tool_prefix)-1u, 0, &prefix_ids, &prefix_count, error);
        if (status != LIE_OK) return status;
    }
    status = lie_deepseek41_tokenize_alloc(tokenizer, content, content_bytes,
        0, &content_ids, &content_count, error);
    if (status != LIE_OK) {
        lie_deepseek41_token_ids_free(&prefix_ids);
        return status;
    }
    if (prefix_count > SIZE_MAX - content_count ||
        prefix_count + content_count > SIZE_MAX - marker_count) {
        lie_deepseek41_token_ids_free(&prefix_ids);
        lie_deepseek41_token_ids_free(&content_ids);
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat message token count overflows");
    }
    const size_t count = marker_count + prefix_count + content_count;
    if (count > SIZE_MAX / sizeof(*out)) {
        lie_deepseek41_token_ids_free(&prefix_ids);
        lie_deepseek41_token_ids_free(&content_ids);
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat message size overflows");
    }
    *required = count;
    if (count > capacity) {
        lie_deepseek41_token_ids_free(&prefix_ids);
        lie_deepseek41_token_ids_free(&content_ids);
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 chat message destination is too small");
    }
    size_t position = 0;
    if (marker_count) out[position++] = marker_first;
    if (marker_second >= 0) out[position++] = marker_second;
    if (prefix_count) {
        memcpy(out + position, prefix_ids, prefix_count * sizeof(*out));
        position += prefix_count;
    }
    if (content_count) memcpy(out + position, content_ids, content_count * sizeof(*out));
    lie_deepseek41_token_ids_free(&prefix_ids);
    lie_deepseek41_token_ids_free(&content_ids);
    return LIE_OK;
}

lie_status lie_deepseek41_tokenize_chat_sequence(const lie_deepseek41_tokenizer *tokenizer,
        const lie_deepseek41_chat_message *messages, size_t message_count,
        int append_assistant_prefix, int32_t *out, size_t capacity,
        size_t *required, lie_error *error) {
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!out && capacity) ||
        (!messages && message_count) ||
        (append_assistant_prefix != 0 && append_assistant_prefix != 1))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 chat sequence arguments");
    if (message_count > LIE_DEEPSEEK41_CHAT_MAX_MESSAGES)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat sequence has too many messages");

    size_t input_bytes = 0;
    for (size_t i = 0; i < message_count; ++i) {
        if (!messages[i].content && messages[i].content_bytes)
            return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 chat message text");
        if (messages[i].content_bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES - input_bytes)
            return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat sequence exceeds 8 MiB");
        input_bytes += messages[i].content_bytes;
    }

    size_t total = 1u; /* BOS */
    for (size_t i = 0; i < message_count; ++i) {
        size_t fragment_count = 0;
        lie_error local_error = {{0}};
        lie_status status = lie_deepseek41_tokenize_chat_message(tokenizer,
            messages[i].role, messages[i].content, messages[i].content_bytes,
            NULL, 0, &fragment_count, &local_error);
        if (status != LIE_OK && status != LIE_BUFFER_SMALL) {
            if (error) *error = local_error;
            return status;
        }
        if (fragment_count > SIZE_MAX - total)
            return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat sequence token count overflows");
        total += fragment_count;
    }
    if (append_assistant_prefix) {
        if (total > SIZE_MAX - 2u)
            return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat sequence token count overflows");
        total += 2u;
    }
    if (total > SIZE_MAX / sizeof(*out))
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat sequence size overflows");
    *required = total;
    if (total > capacity)
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 chat sequence destination is too small");

    int32_t *assembled = malloc(total * sizeof(*assembled));
    if (!assembled) return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 chat sequence");
    size_t position = 0;
    assembled[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_BOS];
    for (size_t i = 0; i < message_count; ++i) {
        size_t fragment_count = 0;
        lie_error local_error = {{0}};
        lie_status status = lie_deepseek41_tokenize_chat_message(tokenizer,
            messages[i].role, messages[i].content, messages[i].content_bytes,
            assembled + position, total - position, &fragment_count, &local_error);
        if (status != LIE_OK) {
            free(assembled);
            if (error) *error = local_error;
            return status;
        }
        if (fragment_count > total - position) {
            free(assembled);
            return fail(error, LIE_INVALID, "DeepSeek V4.1 chat sequence changed during encoding");
        }
        position += fragment_count;
    }
    if (append_assistant_prefix) {
        assembled[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_ASSISTANT];
        assembled[position++] = (int32_t)tokenizer->special[LIE_DEEPSEEK41_TOKEN_THINK_END];
    }
    if (position != total) {
        free(assembled);
        return fail(error, LIE_INVALID, "DeepSeek V4.1 chat sequence size changed during encoding");
    }
    memcpy(out, assembled, total * sizeof(*out));
    free(assembled);
    if (error) error->message[0] = 0;
    return LIE_OK;
}

lie_status lie_deepseek41_tokenize_prompt(const lie_deepseek41_tokenizer *tokenizer,
        const char *text, size_t bytes, const lie_prompt_span *content,
        size_t content_count, size_t begin, size_t end,
        int32_t *out, size_t capacity, size_t *required, lie_error *error) {
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!out && capacity) ||
        content_count > LIE_PROMPT_MAX_SPANS ||
        (content_count && !content) || (!text && bytes))
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 prompt arguments");
    if (bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 rendered prompt exceeds 8 MiB");
    if (content_count > (SIZE_MAX - 1u) / 2u)
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 prompt plan size overflows");

    lie_prompt_special specials[LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT];
    for (unsigned i = 0; i < LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT; ++i) {
        const token_view *token = tokenizer->tokens + tokenizer->special[i];
        specials[i] = (lie_prompt_special){(const char *)token->data, token->bytes};
    }
    lie_prompt_description description;
    lie_prompt_description_init(&description);
    description.text = text;
    description.bytes = bytes;
    description.begin = begin;
    description.end = end;
    description.content = content;
    description.content_count = content_count;
    description.specials = specials;
    description.special_count = LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT;
    size_t plan_count = 0;
    lie_prompt_status prompt_status = lie_prompt_plan(&description, NULL, 0, &plan_count);
    if (prompt_status != LIE_PROMPT_OK && prompt_status != LIE_PROMPT_BUFFER_SMALL)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 literal-content plan");
    const size_t plan_capacity = content_count * 2u + 1u;
    lie_prompt_segment *plan = calloc(plan_capacity, sizeof(*plan));
    if (!plan) return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 prompt plan");
    prompt_status = lie_prompt_plan(&description, plan, plan_capacity, &plan_count);
    if (prompt_status != LIE_PROMPT_OK) {
        free(plan);
        return fail(error, LIE_INVALID, "DeepSeek V4.1 prompt plan changed during encoding");
    }

    size_t total = 0;
    for (size_t i = 0; i < plan_count; ++i) {
        size_t need = 0;
        lie_status status = lie_deepseek41_tokenize(tokenizer,
            text + plan[i].offset, plan[i].bytes, plan[i].parse_special,
            NULL, 0, &need, error);
        if (status != LIE_OK && status != LIE_BUFFER_SMALL) {
            free(plan);
            return status;
        }
        if (need > SIZE_MAX - total) {
            free(plan);
            return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 prompt token count overflows");
        }
        total += need;
    }
    if (total > SIZE_MAX / sizeof(int32_t)) {
        free(plan);
        return fail(error, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 prompt token output overflows");
    }
    *required = total;
    if (total > capacity) {
        free(plan);
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 prompt token destination is too small");
    }
    int32_t *ids = total ? malloc(total * sizeof(*ids)) : NULL;
    if (total && !ids) {
        free(plan);
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 prompt tokens");
    }
    size_t used = 0;
    lie_status status = LIE_OK;
    for (size_t i = 0; i < plan_count; ++i) {
        size_t need = 0;
        status = lie_deepseek41_tokenize(tokenizer,
            text + plan[i].offset, plan[i].bytes, plan[i].parse_special,
            ids ? ids + used : NULL, total - used, &need, error);
        if (status != LIE_OK) break;
        if (need > total - used) {
            status = LIE_INVALID;
            break;
        }
        used += need;
    }
    if (status == LIE_OK && used != total) status = LIE_INVALID;
    if (status == LIE_OK) {
        if (used) memcpy(out, ids, used * sizeof(*ids));
        *required = used;
    }
    free(ids);
    free(plan);
    return status == LIE_OK ? status :
        fail(error, status, status == LIE_RESOURCE_LIMIT ?
            "DeepSeek V4.1 prompt tokenization exceeds its bound" :
            "Cannot encode DeepSeek V4.1 prompt plan");
}

void lie_deepseek41_token_ids_free(int32_t **ptr) {
    if (!ptr) return;
    free(*ptr); *ptr = NULL;
}

static uint32_t decode_utf8(const unsigned char *data, size_t bytes, size_t *position) {
    unsigned char c = data[*position];
    if (c < 0x80u || *position + 1u >= bytes) { ++*position; return c; }
    if ((c & 0xe0u) == 0xc0u && *position + 1u < bytes) {
        uint32_t cp = ((uint32_t)(c & 0x1fu) << 6) | (data[*position+1u] & 0x3fu);
        *position += 2u; return cp;
    }
    if ((c & 0xf0u) == 0xe0u && *position + 2u < bytes) {
        uint32_t cp = ((uint32_t)(c & 0x0fu) << 12) |
            ((uint32_t)(data[*position+1u] & 0x3fu) << 6) | (data[*position+2u] & 0x3fu);
        *position += 3u; return cp;
    }
    if ((c & 0xf8u) == 0xf0u && *position + 3u < bytes) {
        uint32_t cp = ((uint32_t)(c & 0x07u) << 18) |
            ((uint32_t)(data[*position+1u] & 0x3fu) << 12) |
            ((uint32_t)(data[*position+2u] & 0x3fu) << 6) | (data[*position+3u] & 0x3fu);
        *position += 4u; return cp;
    }
    ++*position;
    return c;
}
static int literal_control(const token_view *token) {
    static const unsigned char bar[] = {0xef, 0xbd, 0x9c};
    if (token->bytes < sizeof(bar)) return 0;
    for (size_t i = 0; i + sizeof(bar) <= token->bytes; ++i)
        if (!memcmp(token->data + i, bar, sizeof(bar))) return 1;
    return 0;
}
static size_t token_text_bytes(const lie_deepseek41_tokenizer *tokenizer,
        const token_view *token) {
    if (literal_control(token)) return token->bytes;
    size_t position = 0, count = 0;
    while (position < token->bytes) {
        uint32_t cp = decode_utf8(token->data, token->bytes, &position);
        if (cp < sizeof(tokenizer->decoded_byte) / sizeof(tokenizer->decoded_byte[0]) &&
            tokenizer->decoded_byte[cp] != UINT16_MAX) ++count;
    }
    return count;
}
lie_status lie_deepseek41_token_text(const lie_deepseek41_tokenizer *tokenizer,
        int32_t id, char *out, size_t capacity, size_t *required, lie_error *error) {
    if (error) error->message[0] = 0;
    if (required) *required = 0;
    if (!tokenizer || !required || (!out && capacity) || id < 0 ||
        (uint32_t)id >= tokenizer->count)
        return fail(error, LIE_INVALID, "Invalid DeepSeek V4.1 token text request");
    const token_view *token = tokenizer->tokens + (uint32_t)id;
    size_t count = token_text_bytes(tokenizer, token);
    *required = count;
    if (count > capacity)
        return fail(error, LIE_BUFFER_SMALL, "DeepSeek V4.1 token text destination is too small");
    if (literal_control(token)) {
        if (count) memcpy(out, token->data, count);
        return LIE_OK;
    }
    size_t position = 0, written = 0;
    while (position < token->bytes) {
        uint32_t cp = decode_utf8(token->data, token->bytes, &position);
        if (cp < sizeof(tokenizer->decoded_byte) / sizeof(tokenizer->decoded_byte[0]) &&
            tokenizer->decoded_byte[cp] != UINT16_MAX)
            out[written++] = (char)tokenizer->decoded_byte[cp];
    }
    return LIE_OK;
}
