/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ENGRAM_H
#define LIE_DEEPSEEK41_ENGRAM_H
#include "lie/deepseek41_config.h"
#include "lie/row_reader.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_DEEPSEEK41_ENGRAM_COLUMNS 24u
#define LIE_DEEPSEEK41_ENGRAM_WIDTH 256u
#define LIE_DEEPSEEK41_ENGRAM_ROW_BYTES 264u

typedef struct lie_deepseek41_engram lie_deepseek41_engram;
typedef struct {
    uint32_t tail[3]; /* Compressed IDs, newest first. Copy to checkpoint. */
} lie_deepseek41_engram_history;

void lie_deepseek41_engram_history_reset(lie_deepseek41_engram_history *);

/* Output is [table][token][column], ready for the two generic row readers.
 * A zero text mask breaks n-grams across that token. The device graph must
 * suppress Engram at those positions. The history and output are unchanged
 * on refusal. Advance a candidate history and commit it with the frontier. */
lie_status lie_deepseek41_engram_rows(const lie_deepseek41_engram *,
    lie_deepseek41_engram_history *, const uint32_t *tokens, const uint8_t *text_mask,
    size_t count, uint32_t *rows, size_t capacity);

/* Borrow a bounded reader for one table. The generic row I/O API owns the
 * submit/collect/cancel contract. Callers retain their output through GPU
 * completion after collecting the I/O ticket. Do not close a borrowed reader. */
lie_row_reader *lie_deepseek41_engram_reader(const lie_deepseek41_engram *, uint32_t table);
/* Exclusive and checked, with the same retry semantics as row_reader_close. */
lie_row_status lie_deepseek41_engram_close(lie_deepseek41_engram **, int *io_errno);

#ifdef __cplusplus
}
#endif
#endif
