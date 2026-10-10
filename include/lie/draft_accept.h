/* SPDX-License-Identifier: MIT */
#ifndef LIE_DRAFT_ACCEPT_H
#define LIE_DRAFT_ACCEPT_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DRAFT_ACCEPT_ABI 1u
#define LIE_DRAFT_ACCEPT_MAX_ROWS 65535u
typedef struct {
    uint32_t abi_version,struct_bytes,rows,room,eos_count;
    const int32_t *tokens,*parents,*sampled,*eos;
    void *workspace;
    size_t workspace_bytes;
    uint32_t *path;
    uint32_t path_capacity;
} lie_draft_accept_args;
typedef struct {uint32_t kept;int32_t terminal;} lie_draft_accept_result;
/* Original TensorFold cuda.streams.accept metadata, independent of model,
 * platform and client. First duplicate (parent,token) wins; root always stays,
 * including room0; EOS stops before following a child. Arbitrary parent keys
 * are preserved. Caller supplies aligned, disjoint work
 * storage and max(1,room) path cells, including for cycles. No allocation,
 * sampling, numerical execution, completion or State publication occurs.
 * Refusal leaves path/result unchanged; scratch is private caller storage. */
lie_status lie_draft_accept_plan(uint32_t rows,size_t *,lie_error *);
lie_status lie_draft_accept(const lie_draft_accept_args *,lie_draft_accept_result *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
