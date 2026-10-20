/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_VOCAB_H
#define LIE_QWEN_MTP_VOCAB_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Gufo a38917ab MtpDraftVocab policy, with C17-owned bounded storage.
 * This maps proposal rows only. Target verification keeps the full vocabulary.
 * An owner must reset after replacing/truncating its committed token history. */
typedef struct lie_qwen_mtp_vocab lie_qwen_mtp_vocab;
typedef bool (*lie_qwen_mtp_special_token)(void *, int32_t);
#define LIE_QWEN_MTP_DRAFT_PREFIX 98304u
#define LIE_QWEN_MTP_DRAFT_TABLE 1024u
#define LIE_QWEN_MTP_DRAFT_WINDOW 32u
lie_status lie_qwen_mtp_vocab_open(uint32_t vocabulary, uint32_t prefix,
    uint32_t slots, uint32_t window, size_t budget,
    lie_qwen_mtp_special_token, void *context,
    lie_qwen_mtp_vocab **out, lie_error *);
void lie_qwen_mtp_vocab_close(lie_qwen_mtp_vocab **);
void lie_qwen_mtp_vocab_reset(lie_qwen_mtp_vocab *);
/* No allocation. Added rows are the table range [first_added, count).
 * Invalid ranges/IDs fail before mutation. Negative IDs remain untabled misses,
 * matching the donor policy. The whole committed prefix must be supplied. */
lie_status lie_qwen_mtp_vocab_catch_up(lie_qwen_mtp_vocab *,
    const int32_t *committed, size_t count, uint32_t *first_added, lie_error *);
bool lie_qwen_mtp_vocab_fits(const lie_qwen_mtp_vocab *, int32_t anchor);
bool lie_qwen_mtp_vocab_quiet(const lie_qwen_mtp_vocab *);
const int32_t *lie_qwen_mtp_vocab_ids(const lie_qwen_mtp_vocab *);
uint32_t lie_qwen_mtp_vocab_count(const lie_qwen_mtp_vocab *);
uint32_t lie_qwen_mtp_vocab_specials(const lie_qwen_mtp_vocab *);
uint32_t lie_qwen_mtp_vocab_prefix(const lie_qwen_mtp_vocab *);
size_t lie_qwen_mtp_vocab_scanned(const lie_qwen_mtp_vocab *);
size_t lie_qwen_mtp_vocab_owned_bytes(const lie_qwen_mtp_vocab *);
uint64_t lie_qwen_mtp_vocab_epoch(const lie_qwen_mtp_vocab *);
/* Tag a completed head for an externally verified pending predictor/parent.
 * A match only proves the row-map generation/count and subset mode unchanged;
 * the caller must independently verify the same predictor position and parent.
 * Clear before replacing pending predictor work; mark only after successful
 * head completion. Reset/restore invalidates it. This is runtime-only state. */
void lie_qwen_mtp_vocab_pending_head_clear(lie_qwen_mtp_vocab *);
void lie_qwen_mtp_vocab_pending_head_mark(lie_qwen_mtp_vocab *, bool subset);
bool lie_qwen_mtp_vocab_pending_head_matches(const lie_qwen_mtp_vocab *, bool subset);
/* Q8_0 output rows are copied without decoding/requantizing. This plan also
 * charges the table ID plane; unsupported storage retains the full head. */
typedef struct { size_t row_bytes, allocation_bytes; } lie_qwen_mtp_vocab_device;
bool lie_qwen_mtp_vocab_device_plan(uint32_t storage_type, uint32_t columns,
    uint32_t slots, lie_qwen_mtp_vocab_device *);
#ifdef __cplusplus
}
#endif
#endif
