/* SPDX-License-Identifier: MIT */
/* Synthetic HOST full-wire data only: no model, tokenizer or GPU. */
#define _POSIX_C_SOURCE 200809L
#include "lie/sampling_trace.h"
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    assert(argc == 4);
    const unsigned jobs = (unsigned)strtoul(argv[2], NULL, 10);
    const unsigned mode = (unsigned)strtoul(argv[3], NULL, 10);
    assert((jobs == 1 || jobs == 3) && mode <= 9);
    int directory = open(argv[1], O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    assert(directory >= 0);
    lie_sampling_trace_options options;
    lie_sampling_trace_options_init(&options);
    options.max_bytes = 64u * 1024u * 1024u;
    options.max_events = 512;
    lie_sampling_trace *trace = NULL;
    assert(lie_sampling_trace_openat(directory, &options, &trace, NULL) == LIE_OK);
    lie_core_sampling_observer sink;
    assert(lie_sampling_trace_observer(trace, &sink, NULL) == LIE_OK);
    float *row = calloc(248320, sizeof(*row));
    assert(row != NULL);
    row[2] = 1000; /* Legitimate singleton after exp underflow, RNG unchanged. */
    uint64_t callbacks = 0;
    for (unsigned job = 1; job <= jobs; ++job) {
        const uint32_t position = jobs == 3 && job == 1 ? 8036u : 9911u;
        uint32_t history[64];
        for (unsigned i = 0; i < 64; ++i) history[i] = 7;
        if (jobs == 3 && job == 1) history[63] = 50;
        lie_core_sampling_event event = {
            .abi_version = LIE_CORE_SAMPLING_OBSERVER_ABI, .struct_bytes = sizeof(event),
            .kind = LIE_CORE_SAMPLING_BEGIN, .job_id = job,
            .output_identity = "HOST-SYNTHETIC-NOT-INFERENCE", .position_before = position,
            .reserved_tokens = 1, .reasoning_before = true, .status = LIE_OK};
        sink.observe(sink.context, &event); ++callbacks;
        lie_sampling_observation decision = {
            .abi_version = LIE_SAMPLING_OBSERVER_ABI, .struct_bytes = sizeof(decision),
            .kind = LIE_SAMPLING_OBSERVE_TARGET_DRAW, .token = 2,
            .rng_before = 42, .rng_after = 42, .logits = row, .logit_count = 248320,
            .history = history, .history_count = 64};
        lie_dry_options dry = {LIE_DRY_ABI, sizeof(dry), 1, 1.75f, 8, 64};
        lie_dry_breaker breakers[] = {{17, 0, {0}}, {18, 0, {0}}, {19, 0, {0}},
                                     {20, 0, {0}}, {21, 0, {0}}};
        lie_sampling_scope_controls controls = {
            .abi_version = LIE_SAMPLING_SCOPE_ABI, .struct_bytes = sizeof(controls),
            .policy = {.temperature = 1, .top_k = 20, .top_p = .95f, .min_keep = 0,
                .seed = 42, .repeat_penalty = 1, .repeat_last_n = 64},
            .dry = &dry, .breakers = breakers, .breaker_count = mode == 9 ? 5 : 3,
            .dry_history = {{history, NULL}, {64, 0}}};
        if (mode == 1 && jobs == 3 && job >= 2) row[17] = 1;
        if (mode == 2) decision.rng_before = 43;
        if (mode == 3) decision.deferred = 1;
        if (mode == 4) history[63] = 9;
        if (mode == 5) { const uint32_t bits = 0x7fc00000u; memcpy(row + 17, &bits, sizeof(bits)); }
        if (mode == 6 && jobs == 3 && job >= 2) row[17] = -0.0f;
        if (mode == 7) decision.token = 3;
        if (mode == 8) controls.policy.min_keep = 1;
        event.kind = LIE_CORE_SAMPLING_DECISION;
        event.decision = &decision;
        event.controls = &controls;
        sink.observe(sink.context, &event); ++callbacks;
        lie_mtp_outcome outcome = {.status = LIE_OK, .tokens = {2}, .emitted = 1,
                                   .position = position + 1};
        event.kind = LIE_CORE_SAMPLING_END;
        event.decision = NULL;
        event.controls = NULL;
        event.outcome = &outcome;
        sink.observe(sink.context, &event); ++callbacks;
    }
    memset(row, 0xa5, 248320u * sizeof(*row));
    free(row); /* Writer must already own serialized bytes. */
    lie_core_sampling_info core = {
        .abi_version = LIE_CORE_SAMPLING_OBSERVER_ABI, .struct_bytes = sizeof(core),
        .revision = 1, .delivered_events = callbacks, .scopes = jobs, .enabled = 1};
    lie_sampling_trace_info info;
    lie_sampling_trace_info_init(&info);
    assert(lie_sampling_trace_close(&trace, &core, &info, NULL) == LIE_OK);
    assert(info.complete && !info.failed && info.decisions_written == jobs);
    assert(close(directory) == 0);
    printf("{\"classification\":\"HOST-FIXTURE-NOT-INFERENCE\","
        "\"events\":%llu,\"decisions\":%llu,\"GPU_used\":false}\n",
        (unsigned long long)info.events_written, (unsigned long long)info.decisions_written);
    return 0;
}
