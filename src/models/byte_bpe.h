/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODELS_BYTE_BPE_H
#define LIE_MODELS_BYTE_BPE_H
#include "lie/executor.h"
#include <stddef.h>
#include <stdint.h>

/* Model-specific code owns vocabulary admission and text splitting. This
 * component applies ranked byte-pair merges to one already split piece.
 * The caller reserves at least its total input-byte count for output IDs:
 * merging never increases that count. */
typedef struct {
    uint64_t key;
    uint32_t rank, result;
} lie_byte_bpe_merge;

static inline size_t lie_byte_bpe_pair_slot(uint64_t key, size_t capacity) {
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (size_t)(key ^ (key >> 31)) & (capacity - 1);
}

lie_status lie_byte_bpe_piece(const uint32_t byte_ids[256],
                              const lie_byte_bpe_merge *merges,
                              size_t merge_capacity, const unsigned char *text,
                              size_t bytes, int32_t *out, size_t *used);
#endif
