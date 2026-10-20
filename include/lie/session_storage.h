/* SPDX-License-Identifier: MIT */
#ifndef LIE_SESSION_STORAGE_H
#define LIE_SESSION_STORAGE_H
#include "lie/status.h"
#include "lie/qwen_mtp_vocab.h"
#include "lie/qwen_prompt_lookup.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { LIE_SESSION_STORAGE_I32, LIE_SESSION_STORAGE_F32 } lie_session_storage_type;
/* Move-only host storage. Initialize data/count/capacity to zero and select
 * type once. Metadata is changed only through these functions; live elements
 * may be written by their serialized owner. Retire borrowers before mutation.
 * No GPU, inference, thread, RNG or global cache. */
typedef struct lie_session_buffer {
    void *data;
    size_t count, capacity;
    lie_session_storage_type type;
} lie_session_buffer;
/* Maximum element count matches the selected GNU vector difference limit. */
size_t lie_session_buffer_max_count(const lie_session_buffer *);
lie_status lie_session_buffer_reserve(lie_session_buffer *, size_t);
/* Resize value-initializes newly live elements to zero. Shrink/clear retain
 * capacity; append/resize growth preserves selected vector size-based growth. */
lie_status lie_session_buffer_resize(lie_session_buffer *, size_t);
lie_status lie_session_buffer_append(lie_session_buffer *, const void *, size_t);
lie_status lie_session_buffer_assign(lie_session_buffer *, const void *, size_t);
void lie_session_buffer_clear(lie_session_buffer *);
void lie_session_buffer_release(lie_session_buffer *);
/* Same-type move releases destination, transfers exact allocations and leaves
 * source empty/reusable. Self move is a no-op. Records must not overlap. */
lie_status lie_session_buffer_move(lie_session_buffer *, lie_session_buffer *);
typedef struct lie_qwen_session_stats {
#ifdef __cplusplus
    uint64_t cycles{0}, drafted{0}, accepted{0}, copied{0}, copied_accepted{0};
#else
    uint64_t cycles, drafted, accepted, copied, copied_accepted;
#endif
} lie_qwen_session_stats;
typedef struct lie_qwen_session_host {
    lie_session_buffer tokens, logits, verify_logits;
    int32_t draft_token;
    uint32_t hidden_base;
    lie_qwen_session_stats statistics;
    bool valid;
    lie_qwen_mtp_vocab *mtp_vocab;
    lie_qwen_prompt_lookup *prompt_lookup;
} lie_qwen_session_host;
/* Fresh body only; no allocation. Owner is noncopyable/nonmovable because
 * private projection views borrow these buffer records. */
void lie_qwen_session_host_init(lie_qwen_session_host *);
void lie_qwen_session_host_release(lie_qwen_session_host *);
/* Owned allocation bytes, including optional children but excluding the root
 * body and allocator overhead. */
size_t lie_qwen_session_host_owned_bytes(const lie_qwen_session_host *);
#ifdef __cplusplus
}
#endif
#endif
