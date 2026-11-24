/* SPDX-License-Identifier: MIT */
/* Engram row selection follows antirez/ds4 b3f50180, ds4_engram.c.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE. */
#include "deepseek41_engram_internal.h"
#include <stdio.h>
#include <stdlib.h>

enum { ORDER = 4, HEADS = 8 };
_Static_assert((ORDER - 1) * HEADS == LIE_DEEPSEEK41_ENGRAM_COLUMNS, "Engram columns");

struct lie_deepseek41_engram {
    uint32_t vocab_size, compressed_size, pad_id;
    uint32_t primes[LIE_DEEPSEEK41_ENGRAM_COUNT * LIE_DEEPSEEK41_ENGRAM_COLUMNS];
    uint32_t offsets[LIE_DEEPSEEK41_ENGRAM_COUNT * LIE_DEEPSEEK41_ENGRAM_COLUMNS];
    uint64_t multipliers[LIE_DEEPSEEK41_ENGRAM_COUNT * ORDER];
    lie_row_reader *readers[LIE_DEEPSEEK41_ENGRAM_COUNT];
    uint32_t token_map[];
};

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error)
        snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}

static bool load_hash_layout(lie_deepseek41_engram *owner, const lie_gguf_file *file,
                             const lie_deepseek41_weight_layout *layout) {
    uint64_t compressed, pad;
    size_t found;
    if (lie_gguf_metadata_u64(file, "deepseek41.engram.compressed_vocab_size", &compressed, NULL) != LIE_OK ||
        !compressed || compressed > INT32_MAX ||
        lie_gguf_metadata_u64(file, "deepseek41.engram.pad_id", &pad, NULL) != LIE_OK ||
        pad >= compressed ||
        lie_gguf_metadata_array_u32(file, "deepseek41.engram.token_map", owner->token_map,
                                   owner->vocab_size, &found, NULL) != LIE_OK ||
        found != owner->vocab_size ||
        lie_gguf_metadata_array_u32(file, "deepseek41.engram.primes", owner->primes,
                                   sizeof(owner->primes) / sizeof(*owner->primes),
                                   &found, NULL) != LIE_OK ||
        found != sizeof(owner->primes) / sizeof(*owner->primes) ||
        lie_gguf_metadata_array_u64(file, "deepseek41.engram.multipliers", owner->multipliers,
                                   sizeof(owner->multipliers) / sizeof(*owner->multipliers),
                                   &found, NULL) != LIE_OK ||
        found != sizeof(owner->multipliers) / sizeof(*owner->multipliers))
        return false;
    owner->compressed_size = (uint32_t)compressed;
    owner->pad_id = (uint32_t)pad;
    for (uint32_t i = 0; i < owner->vocab_size; ++i)
        if (owner->token_map[i] >= compressed)
            return false;
    for (size_t i = 0; i < sizeof(owner->multipliers) / sizeof(*owner->multipliers); ++i)
        if (!(owner->multipliers[i] & 1u) || owner->multipliers[i] > INT64_MAX / compressed)
            return false;
    for (size_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        uint64_t rows = 0;
        for (size_t c = 0; c < LIE_DEEPSEEK41_ENGRAM_COLUMNS; ++c) {
            size_t n = t * LIE_DEEPSEEK41_ENGRAM_COLUMNS + c;
            if (owner->primes[n] < 2 || rows + owner->primes[n] > layout->engram[t].rows)
                return false;
            owner->offsets[n] = (uint32_t)rows;
            rows += owner->primes[n];
        }
        if (rows != layout->engram[t].rows)
            return false;
    }
    return true;
}

lie_row_status lie_deepseek41_engram_close(lie_deepseek41_engram **ptr, int *io_errno) {
    if (io_errno)
        *io_errno = 0;
    if (!ptr || !*ptr)
        return LIE_ROW_OK;
    lie_deepseek41_engram *owner = *ptr;
    for (size_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        lie_row_status status = lie_row_reader_close(&owner->readers[t], io_errno);
        if (status != LIE_ROW_OK)
            return status;
    }
    free(owner);
    *ptr = NULL;
    return LIE_ROW_OK;
}

lie_status lie_deepseek41_engram_create(const lie_gguf_file *file,
    const lie_deepseek41_config *config, const lie_deepseek41_weight_layout *layout,
    const lie_row_reader_options *options, lie_deepseek41_engram **out, lie_error *error) {
    lie_deepseek41_engram *owner = calloc(1, sizeof(*owner) +
                                            (size_t)config->vocabulary * sizeof(*owner->token_map));
    if (!owner)
        return fail(error, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 Engram layout");
    owner->vocab_size = config->vocabulary;
    lie_status status = LIE_INVALID;
    if (!load_hash_layout(owner, file, layout)) {
        fail(error, status, "Invalid DeepSeek V4.1 Engram hash metadata");
        goto failed;
    }
    lie_row_reader_options geometry = *options;
    geometry.descriptor = lie_gguf_file_fd(file);
    geometry.elements = LIE_DEEPSEEK41_ENGRAM_WIDTH;
    geometry.encoding = LIE_WEIGHT_ENCODING_E4M3_E8M0_ROW264;
    for (size_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
        geometry.offset = layout->engram[t].offset;
        geometry.rows = layout->engram[t].rows;
        lie_row_status rc = lie_row_reader_create(&geometry, &owner->readers[t]);
        if (rc != LIE_ROW_OK) {
            status = rc == LIE_ROW_INVALID ? LIE_INVALID :
                     rc == LIE_ROW_LIMIT ? LIE_RESOURCE_LIMIT : LIE_BACKEND_FAILED;
            fail(error, status, "Cannot open DeepSeek V4.1 Engram row reader");
            goto failed;
        }
    }
    status = lie_gguf_file_check(file, error);
    if (status == LIE_OK) {
        *out = owner;
        return LIE_OK;
    }
failed:
    if (lie_deepseek41_engram_close(&owner, NULL) != LIE_ROW_OK)
        *out = owner;
    return status;
}

void lie_deepseek41_engram_history_reset(lie_deepseek41_engram_history *history) {
    if (history)
        *history = (lie_deepseek41_engram_history){{UINT32_MAX, UINT32_MAX, UINT32_MAX}};
}

static bool overlap(const void *x, size_t x_bytes, const void *y, size_t y_bytes) {
    uintptr_t a = (uintptr_t)x, b = (uintptr_t)y;
    return x_bytes && y_bytes &&
        (a > UINTPTR_MAX - x_bytes || b > UINTPTR_MAX - y_bytes ||
         (a < b + y_bytes && b < a + x_bytes));
}

lie_status lie_deepseek41_engram_rows(const lie_deepseek41_engram *owner,
    lie_deepseek41_engram_history *history, const uint32_t *tokens, const uint8_t *text_mask,
    size_t count, uint32_t *rows, size_t capacity) {
    const size_t per_token = LIE_DEEPSEEK41_ENGRAM_COUNT * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
    if (!owner || !history || (count && (!tokens || !rows)) ||
        count > SIZE_MAX / per_token / sizeof(*rows))
        return LIE_INVALID;
    if (capacity < count * per_token)
        return LIE_BUFFER_SMALL;
    const size_t row_bytes = count * per_token * sizeof(*rows);
    const size_t token_bytes = count * sizeof(*tokens);
    const size_t mask_bytes = text_mask ? count : 0;
    if (overlap(rows, row_bytes, tokens, token_bytes) ||
        overlap(rows, row_bytes, history, sizeof(*history)) ||
        overlap(rows, row_bytes, text_mask, mask_bytes) ||
        overlap(history, sizeof(*history), tokens, token_bytes) ||
        overlap(history, sizeof(*history), text_mask, mask_bytes))
        return LIE_INVALID;
    for (size_t j = 0; j < ORDER - 1; ++j)
        if (history->tail[j] != UINT32_MAX && history->tail[j] >= owner->compressed_size)
            return LIE_INVALID;
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] >= owner->vocab_size)
            return LIE_INVALID;
    for (size_t i = 0; i < count; ++i) {
        uint32_t current = text_mask && !text_mask[i] ? UINT32_MAX : owner->token_map[tokens[i]];
        uint32_t ids[ORDER] = {current, history->tail[0], history->tail[1], history->tail[2]};
        bool blocked = false;
        for (size_t j = 0; j < ORDER; ++j) {
            blocked |= ids[j] == UINT32_MAX;
            if (blocked)
                ids[j] = owner->pad_id;
        }
        for (size_t t = 0; t < LIE_DEEPSEEK41_ENGRAM_COUNT; ++t) {
            const uint64_t *mul = owner->multipliers + t * ORDER;
            uint64_t hash = (uint64_t)ids[0] * mul[0];
            size_t col = t * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
            uint32_t *out = rows + (t * count + i) * LIE_DEEPSEEK41_ENGRAM_COLUMNS;
            for (size_t j = 1; j < ORDER; ++j) {
                hash ^= (uint64_t)ids[j] * mul[j];
                for (size_t head = 0; head < HEADS; ++head, ++col)
                    *out++ = (uint32_t)(hash % owner->primes[col]) + owner->offsets[col];
            }
        }
        *history = (lie_deepseek41_engram_history){{current, history->tail[0], history->tail[1]}};
    }
    return LIE_OK;
}

lie_row_reader *lie_deepseek41_engram_reader(const lie_deepseek41_engram *owner, uint32_t table) {
    return owner && table < LIE_DEEPSEEK41_ENGRAM_COUNT ? owner->readers[table] : NULL;
}
