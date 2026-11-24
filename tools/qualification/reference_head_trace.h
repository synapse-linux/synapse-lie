/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_REFERENCE_HEAD_TRACE_H
#define LIE_QUAL_REFERENCE_HEAD_TRACE_H

#include "ggml-backend.h"

enum { LIE_QUAL_HEAD_WIDTH = 2560, LIE_QUAL_HEAD_STREAMS = 4 };

/* Last singleton target forward only. The pinned Qwen graph publishes the
 * four residual streams as l_last-47 and the collapsed row as result_norm. */
typedef struct {
    bool active, failed;
    unsigned rows;
    float residual[LIE_QUAL_HEAD_STREAMS * LIE_QUAL_HEAD_WIDTH];
    float mixed[LIE_QUAL_HEAD_WIDTH];
} lie_qual_reference_head_trace;

bool lie_qual_reference_head_callback(struct ggml_tensor *, bool ask, void *);
bool lie_qual_reference_head_independent(const lie_qual_reference_head_trace *,
                                        const float *logits, size_t logit_count);

#endif
