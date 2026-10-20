/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_CHECKPOINT_H
#define LIE_CORE_CHECKPOINT_H
#include "lie/core.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable, in-process prompt checkpoint owned by the common C17 core.
 * This is neither a prefix-cache entry nor a persistent record. It binds the
 * exact physical IDs, model lifetime and prefill configuration. No provider
 * work runs on the caller thread. A checkpoint without a payload records a
 * replay frontier; replay runs in ordinary reactive prefill turns, before the
 * measured suffix, with separate accounting. */
typedef struct lie_core_checkpoint lie_core_checkpoint;
#define LIE_CORE_CHECKPOINT_DEFAULT_LIMIT (UINT64_C(1) << 30)
typedef struct {
    lie_core_checkpoint *resume; /* Borrowed on submit; successful submit retains. */
    bool capture_prompt; /* Capture once before decode; false on the last point. */
    uint64_t max_payload_bytes; /* Zero: replay. Limit is not preallocated RAM. */
} lie_core_checkpoint_options;
/* Same admission/owner/flow/retirement path as lie_core_submit. Currently raw
 * physical tokens only, without vision, steering or protocol cache metadata.
 * Persistent cache policy does not affect this explicit checkpoint operation. */
int lie_core_submit_checkpoint(lie_core *, const lie_core_request *,
                              const lie_core_checkpoint_options *, lie_job **);
/* After successful retirement only. Acquires one independent caller reference.
 * Caller releases it even if the originating core has since been destroyed. */
lie_status lie_job_prompt_checkpoint(lie_job *, lie_core_checkpoint **, lie_error *);
void lie_core_checkpoint_release(lie_core_checkpoint **);
uint32_t lie_core_checkpoint_tokens(const lie_core_checkpoint *);
uint64_t lie_core_checkpoint_payload_bytes(const lie_core_checkpoint *);
#ifdef __cplusplus
}
#endif
#endif
