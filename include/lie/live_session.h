/* SPDX-License-Identifier: MIT */
#ifndef LIE_LIVE_SESSION_H
#define LIE_LIVE_SESSION_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Optional, owner-only resident-session contract. No rewind, forward, device
 * copy or allocation. Check the COMPLETE completed physical history, including
 * sampled output but excluding an unconsumed terminal token. Unsupported
 * providers keep the existing create/close lifecycle. */
lie_status lie_sequence_live_check(lie_sequence *, const int32_t *, size_t,
                                    lie_error *);
/* Called only after detachment from the previous job's cancellation gate.
 * Preserve KV/logits; discard all request-local sampling/grammar/EOS/forced
 * token state. Open configuration at this retained frontier. The first
 * prefill/decode closes configuration again. Failure requires close, never
 * attaching a partially rebound sequence to another job. */
lie_status lie_sequence_live_begin(lie_sequence *, const int32_t *, size_t,
                                    lie_error *);
#ifdef __cplusplus
}
#endif
#endif
