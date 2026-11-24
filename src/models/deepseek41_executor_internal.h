/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_EXECUTOR_INTERNAL_H
#define LIE_DEEPSEEK41_EXECUTOR_INTERNAL_H
#include "deepseek41_chat.h"
#include "deepseek41_runtime.h"
#include "lie/sampling.h"
#include "lie/sequence_policy.h"
#include <pthread.h>
#include <stdatomic.h>

typedef struct {
    uint64_t id;
    lie_sequence *sequence;
    lie_deepseek41_forward *forward;
    lie_deepseek41_frontier frontier;
    const int32_t *input;
    uint32_t rows;
    uint64_t rng;
    int32_t token;
    bool prefill, stop, cancelled, finished;
} lie_deepseek41_call;

struct lie_model {
    pthread_t owner;
    lie_deepseek41_model_metadata *metadata;
    lie_deepseek41_tokenizer *tokenizer;
    lie_deepseek41_resident_plan *fixed;
    lie_deepseek41_gpu *gpu;
    lie_deepseek41_runtime_plan plan;
    lie_sequence *sequence;
    lie_deepseek41_call call;
    uint64_t generation;
    bool admitted;
};

struct lie_sequence {
    lie_model *model;
    lie_deepseek41_frontier frontier;
    lie_sequence_control control;
    lie_sampling_options sampling;
    lie_sampling_probability *probabilities;
    lie_sampling_penalty *penalties;
    float *logits, *bias;
    int32_t *history;
    uint32_t *generated;
    uint8_t *recent;
    uint32_t repeat_last_n;
    uint64_t rng;
    bool logits_valid;
    atomic_bool cancelled;
};

lie_status lie_deepseek41_error(lie_error *, lie_status, const char *);
lie_status lie_deepseek41_model_owner(const lie_model *, lie_error *);
lie_status lie_deepseek41_execution_bind(lie_model *, lie_region_api *, lie_region_resources *, lie_error *);
lie_status lie_deepseek41_execution_close(lie_model *, lie_error *);
#endif
