/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SESSION_CONTROL_H
#define LIE_QWEN_SESSION_CONTROL_H
#include "lie/session_storage.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed immutable execution facts and nonthrowing selected leaves. No
 * ownership transfer, scheduling thread, kernel, extra wait or automatic retry.
 * Model/session binding guarantees stable facts through this call. Leaves may
 * mutate device/controller state; failure retains their exact partial state.
 * Only the C17 owner publishes host tokens/validity after successful forward.
 * reset_device/policy/rewind preserve the original three distinct boundaries. */
typedef struct {
    lie_status host_storage_status;
} lie_qwen_session_control_result;
typedef struct {
    lie_status (*reset_device)(void *, lie_error *);
    lie_status (*reset_policy)(void *, lie_error *);
    lie_status (*rewind)(void *, lie_error *);
    lie_status (*catch_up)(void *, int32_t, lie_error *);
    lie_status (*forward)(void *, const int32_t *, size_t, bool prefill,
        float *logits, lie_error *);
} lie_qwen_session_control_operations;
typedef struct {
    const lie_qwen_session_control_operations *operations;
    void *context;
    uint32_t context_tokens, chunk_tokens, kept_hidden_rows;
    bool mtp;
    lie_qwen_session_control_result *result; /* Optional borrowed exception detail. */
} lie_qwen_session_execution;
/* Caller-serialized, nonreentrant host/device root. Inputs are readable,
 * retained for the whole operation and disjoint from mutable host storage.
 * Existing error strings and validity/reset/publication order are preserved.
 * Reset preserves logits, verification, draft token and statistics, as before.
 * Append allocation failure occurs AFTER forward/hidden-base publication and
 * leaves the session invalid; the operation returns LIE_BACKEND_FAILED because
 * this is not a pre-mutation resource refusal. result records the storage
 * status for private exception projection and is reset at each Sync/Evaluate.
 * Private C++ bindings rethrow captured leaf/storage exceptions only after C
 * returns, preserving original exception identity without unwinding C frames. */
lie_status lie_qwen_session_reset(lie_qwen_session_host *,
    const lie_qwen_session_control_operations *, void *, lie_error *);
lie_status lie_qwen_session_sync(lie_qwen_session_host *,
    const lie_qwen_session_execution *, const int32_t *, size_t, lie_error *);
lie_status lie_qwen_session_evaluate(lie_qwen_session_host *,
    const lie_qwen_session_execution *, int32_t, lie_error *);
/* Rebinding an image prompt invalidates an existing physical history only if
 * its consumed-image identity changes. The caller borrows both identities;
 * attach is a nonthrowing device leaf and publishes no C++ prompt pointer.
 * A failed attach leaves the host invalid for an explicit recovery/reset. */
lie_status lie_qwen_session_configure_vision(lie_qwen_session_host *,
    const lie_qwen_session_control_operations *, void *reset_context,
    const uint8_t *incoming, size_t incoming_bytes,
    const uint8_t *current, size_t current_bytes,
    lie_status (*attach)(void *, lie_error *), void *attach_context, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
