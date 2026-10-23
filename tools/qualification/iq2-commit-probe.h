/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_COMMIT_PROBE_H
#define LIE_QUALIFY_IQ2_COMMIT_PROBE_H
#include "lie/qwen_iq2_commit.h"
/* Private fixed-bounds numerical capability, not a model/phase selector.
 * Borrowed original buffers and stream; no allocation, wait or ownership transfer. */
static inline bool lie_iq2_commit_bindings_valid(const lie_qwen_routed_request *r,
                                               const lie_qwen_routed_bindings *b) {
    lie_qwen_routed_plan p;
    return lie_qwen_iq2_commit_plan(r, b, &p);
}
#endif
