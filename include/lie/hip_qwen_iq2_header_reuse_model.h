/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_IQ2_HEADER_REUSE_MODEL_H
#define LIE_HIP_QWEN_IQ2_HEADER_REUSE_MODEL_H
#include "lie/qwen_iq2_commit.h"
#if !defined(LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC) || !LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC
#error "IQ2 header-reuse model submission is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Shared bench/server C17 owner. The executor invokes this only after selecting
 * the original feature-wide producer. Unsupported qualification envelopes keep
 * that same producer; native tails and other model paths never enter here.
 * Both eligible arms query the exact retained candidate's residency. Borrowed
 * buffers/stream are not retained; failures never retry another producer. */
bool lie_qwen_iq2_header_reuse_model_submit(
    const lie_qwen_iq2_commit_request *, const lie_qwen_iq2_prefill_scope *,
    const lie_qwen_routed_bindings *, bool candidate, void *stream);
bool lie_hip_qwen_iq2_header_reuse_resident(void);
/* Exact saved R671 numerical object, GPU-qualified in R673. */
bool lie_qualify_iq2_feature_header_reuse(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
