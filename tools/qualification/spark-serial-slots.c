/* SPDX-License-Identifier: MIT */
/* Qualification-only link wrapper. Keep the corpus walk at one active
 * request, but reserve the same CUDA model state as the eight-slot server.
 * Never link into the server or a published benchmark. */
#include "lie/cuda_qwen4exp_executor.h"
#include <stdio.h>

lie_status __real_lie_backend_open_batch(const char *, const lie_model_options *,
                                        uint32_t, lie_model **, lie_error *);

lie_status __wrap_lie_backend_open_batch(const char *path, const lie_model_options *options,
                                        uint32_t users, lie_model **model, lie_error *error) {
    if (users != 1) {
        if (error) snprintf(error->message, sizeof(error->message),
                            "Serial Spark qualification requires one active request");
        return LIE_INVALID;
    }
    const uint32_t slots = 8;
    lie_status status = __real_lie_backend_open_batch(path, options, slots, model, error);
    if (status != LIE_OK) return status;
    lie_cuda_qwen4exp_admission_options policy;
    lie_cuda_qwen4exp_weights_sizes sizes;
    status = lie_cuda_qwen4exp_model_policy_snapshot(*model, &policy, &sizes, error);
    if (status != LIE_OK) return status;
    if (policy.sessions != slots) {
        if (error) snprintf(error->message, sizeof(error->message),
                            "Serial Spark qualification did not reserve eight slots");
        return LIE_BACKEND_FAILED;
    }
    fprintf(stderr, "{\"event\":\"qualification_admission\",\"active_requests\":%u,"
                    "\"state_slots\":%u,\"context\":%u,\"chunk\":%u,\"kv_bits\":%u}\n",
            users, policy.sessions, policy.context, policy.chunk, policy.kv_bits);
    return LIE_OK;
}
