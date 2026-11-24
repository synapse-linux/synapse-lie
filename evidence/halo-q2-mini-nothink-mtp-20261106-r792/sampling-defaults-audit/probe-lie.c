/* SPDX-License-Identifier: MIT */
/* CPU HTTP-policy observation only; no executor or model forward. */
#include "lie/chat.h"
#include "lie/sampling.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int lie_sampling_defaults_probe(const char *wire, float values[4], int32_t *top_k,
                                int flags[3]) {
    lie_chat_request request;
    char error[256];
    if (!lie_chat_parse(wire, strlen(wire), "qwen3.8-flash-next", &request, error)) {
        fprintf(stderr, "CPU request parse failed: %s\n", error);
        return 1;
    }
    values[0] = (float)request.generation.temperature;
    values[1] = (float)request.generation.top_p;
    values[2] = (float)request.generation.presence_penalty;
    values[3] = (float)request.generation.frequency_penalty;
    *top_k = (int32_t)request.generation.top_k;
    lie_sampling_policy policy;
    lie_sampling_policy_init(&policy);
    policy.temperature = values[0];
    policy.top_p = values[1];
    policy.presence_penalty = values[2];
    policy.frequency_penalty = values[3];
    policy.top_k = *top_k;
    flags[0] = lie_sampling_policy_uses_random(&policy);
    flags[1] = lie_sampling_policy_unmodified_argmax(&policy, false, false, false);
    flags[2] = lie_sampling_policy_verification_argmax(&policy, false, false, false);
    lie_chat_free(&request);
    return 0;
}
