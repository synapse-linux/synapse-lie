/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXECUTION_H
#define LIE_EXECUTION_H
#include "lie/executor.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Optional owner-thread asynchronous continuation. The completed-return
 * executor ABI remains the default. A provider returns LIE_UNSUPPORTED until
 * it implements the full operation-lifetime contract described below. */
#define LIE_EXECUTION_ABI 1u
typedef enum { LIE_EXECUTION_PREFILL, LIE_EXECUTION_DECODE } lie_execution_kind;
typedef struct {
    uint64_t generation;
    lie_execution_kind kind;
    lie_status status;
    bool active, finished, needs_wakeup;
    uint32_t position;
    lie_decode_result decode;
} lie_execution_info;
typedef struct {
    uint32_t abi_version, struct_bytes;
    int ready_fd; /* Poll only; the consumer must not read this descriptor. */
    lie_status (*prefill)(lie_sequence *, const int32_t *, size_t, uint64_t *, lie_error *);
    lie_status (*decode)(lie_sequence *, uint64_t *, lie_error *);
    lie_status (*progress)(lie_model *, uint64_t, uint32_t, bool,
                           lie_execution_info *, lie_error *);
    lie_status (*release)(lie_model *, uint64_t, lie_error *);
} lie_execution_api;

/* Successful begin borrows sequence/input and takes a model mutation lease.
 * The lease remains held after completion until release. Mutable model,
 * sequence and state APIs, including close, refuse during the lease; the
 * cancellation latch remains thread-safe. progress performs bounded work and
 * owns drainage of ready_fd. An error is not proof of completion: only a
 * matching finished record allows release. Refused release retains the lease.
 * This GLM provider does not implement this ABI and selects synchronous calls. */
lie_status lie_model_execution(lie_model *, lie_execution_api *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
