/* SPDX-License-Identifier: MIT */
#include "deepseek41_executor_internal.h"
#include "lie/live_session.h"
#include <openssl/rand.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t vocabulary = LIE_DEEPSEEK41_VOCABULARY;

static lie_status sequence_owner(const lie_sequence *s, lie_error *e) {
    if (!s)
        return lie_deepseek41_error(e, LIE_INVALID, "Missing DeepSeek V4.1 sequence");
    return lie_deepseek41_model_owner(s->model, e);
}

static lie_sequence_frontier describe(const lie_sequence *s) {
    return (lie_sequence_frontier){
        .sequence = s, .model = s->model, .position = s->frontier.position,
        .context = s->model->plan.session.context, .vocab = vocabulary,
        .valid = s->frontier.usable, .stopped = s->control.stopped,
        .cancelled = atomic_load(&s->cancelled), .forced_token = s->control.forced_token
    };
}

static lie_sequence_setup_state setup(const lie_sequence *s) {
    return (lie_sequence_setup_state){
        .position = s->frontier.position, .sampling_started = s->control.sampling_started,
        .live_configuring = s->control.live_configuring, .stopped = s->control.stopped,
        .prefill_chunk = s->control.prefill_chunk
    };
}

static void free_sampling(lie_sequence *s) {
    free(s->probabilities);
    free(s->penalties);
    free(s->generated);
    free(s->recent);
    free(s->bias);
}

lie_status lie_sequence_create(lie_model *m, lie_sequence **out, lie_error *e) {
    const lie_status status = lie_deepseek41_model_owner(m, e);
    if (status != LIE_OK)
        return status;
    if (!out || *out || !m->admitted)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 sequence admission");
    if (m->sequence || m->call.id)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 sequence slot is occupied");
    lie_sequence *s = calloc(1, sizeof(*s));
    if (!s)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 sequence");
    s->history = malloc((size_t)m->plan.session.context * sizeof(*s->history));
    s->logits = malloc((size_t)vocabulary * sizeof(*s->logits));
    if (!s->history || !s->logits) {
        free(s->history);
        free(s->logits);
        free(s);
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 sequence state");
    }
    s->model = m;
    lie_deepseek41_frontier_init(&s->frontier);
    lie_sequence_control_init(&s->control);
    lie_sampling_options_init(&s->sampling);
    atomic_init(&s->cancelled, false);
    m->sequence = *out = s;
    return LIE_OK;
}

lie_status lie_sequence_close(lie_sequence **ptr, lie_error *e) {
    if (!ptr || !*ptr)
        return LIE_OK;
    lie_sequence *s = *ptr;
    const lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    if (s->model->call.sequence == s)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 sequence still has a live call");
    s->model->sequence = NULL;
    free_sampling(s);
    free(s->history);
    free(s->logits);
    free(s);
    *ptr = NULL;
    return LIE_OK;
}

void lie_sequence_cancel(lie_sequence *s) {
    if (s)
        atomic_store(&s->cancelled, true);
}

lie_status lie_sequence_live_check(lie_sequence *s, const int32_t *tokens, size_t count, lie_error *e) {
    lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    status = lie_sequence_check_live_admission(true, atomic_load(&s->cancelled), e);
    if (status != LIE_OK)
        return status;
    if (s->model->call.id || s->frontier.busy)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 sequence still has a live call");
    const uint32_t position = s->frontier.position;
    const bool valid = s->frontier.usable && (!position || s->logits_valid);
    return lie_sequence_check_live(valid, position, s->history, position, tokens, count, e);
}

lie_status lie_sequence_live_begin(lie_sequence *s, const int32_t *tokens, size_t count, lie_error *e) {
    const lie_status status = lie_sequence_live_check(s, tokens, count, e);
    if (status != LIE_OK)
        return status;
    lie_sampling_options_init(&s->sampling);
    s->rng = 0u;
    s->repeat_last_n = 0u;
    if (s->generated)
        memset(s->generated, 0, (size_t)vocabulary * sizeof(*s->generated));
    if (s->bias)
        memset(s->bias, 0, (size_t)vocabulary * sizeof(*s->bias));
    lie_sequence_control_begin_live(&s->control);
    return LIE_OK;
}

lie_status lie_sequence_configure(lie_sequence *s, const lie_generation_options *o, lie_error *e) {
    lie_status rc = sequence_owner(s, e);
    if (rc != LIE_OK)
        return rc;
    const lie_sequence_setup_state state = setup(s);
    rc = lie_sequence_check_generation_setup(&state, o, e);
    if (rc != LIE_OK)
        return rc;
    lie_penalty_options penalties;
    if (!lie_penalty_options_resolve(NULL, &o->penalties, &penalties))
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 sampling penalties");
    if (penalties.dry.multiplier != 0.0f)
        return lie_deepseek41_error(e, LIE_UNSUPPORTED, "DeepSeek V4.1 DRY sampling is unavailable");
    if (o->logit_bias_count > LIE_LOGIT_BIAS_MAX || (o->logit_bias_count && !o->logit_bias))
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 logit-bias configuration");
    for (size_t i = 0; i < o->logit_bias_count; ++i) {
        if ((uint32_t)o->logit_bias[i].token >= vocabulary || !isfinite(o->logit_bias[i].bias) ||
            fabs(o->logit_bias[i].bias) > 100.0)
            return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 logit-bias entry");
        for (size_t j = 0; j < i; ++j)
            if (o->logit_bias[i].token == o->logit_bias[j].token)
                return lie_deepseek41_error(e, LIE_INVALID, "Repeated DeepSeek V4.1 logit-bias token");
    }

    lie_sampling_options sampling;
    lie_sampling_options_init(&sampling);
    sampling.temperature = (float)o->temperature;
    sampling.top_k = o->top_k;
    sampling.top_p = (float)o->top_p;
    sampling.min_p = (float)o->min_p;
    sampling.repeat_penalty = penalties.repeat_penalty;
    sampling.frequency_penalty = (float)o->frequency_penalty;
    sampling.presence_penalty = (float)o->presence_penalty;
    if (lie_sampling_options_validate(&sampling) != LIE_SAMPLING_OK)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 sampler options");
    const bool history = sampling.repeat_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
                         sampling.presence_penalty != 0.0f;
    uint64_t rng = o->seed >= 0 ? (uint64_t)o->seed : 0u;
    if (sampling.temperature > 0.0f && o->seed < 0 &&
        RAND_bytes((unsigned char *)&rng, sizeof(rng)) != 1)
        return lie_deepseek41_error(e, LIE_BACKEND_FAILED, "Cannot seed DeepSeek V4.1 sampling");

    /* The core configures before prefill. Reuse an existing arena, so a
     * repeated setup never needs two vocabulary-sized reservations. */
    if (sampling.temperature > 0.0f && !s->probabilities)
        s->probabilities = malloc((size_t)vocabulary * sizeof(*s->probabilities));
    if (history && !s->penalties)
        s->penalties = malloc((size_t)vocabulary * sizeof(*s->penalties));
    if (history && !s->generated)
        s->generated = calloc(vocabulary, sizeof(*s->generated));
    if (history && !s->recent)
        s->recent = malloc(vocabulary);
    if (o->logit_bias_count && !s->bias)
        s->bias = calloc(vocabulary, sizeof(*s->bias));
    if ((sampling.temperature > 0.0f && !s->probabilities) ||
        (history && (!s->penalties || !s->generated || !s->recent)) ||
        (o->logit_bias_count && !s->bias))
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 sampling state");
    if (s->bias)
        memset(s->bias, 0, (size_t)vocabulary * sizeof(*s->bias));
    for (size_t i = 0; i < o->logit_bias_count; ++i)
        s->bias[o->logit_bias[i].token] = (float)o->logit_bias[i].bias;
    s->sampling = sampling;
    s->repeat_last_n = penalties.repeat_last_n;
    s->rng = rng;
    return LIE_OK;
}

lie_status lie_sequence_set_eos_policy(lie_sequence *s, lie_eos_policy policy, lie_error *e) {
    lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    const lie_sequence_setup_state state = setup(s);
    status = lie_sequence_check_eos_setup(policy, &state, e);
    if (status == LIE_OK)
        lie_sequence_control_set_eos(&s->control, policy);
    return status;
}

lie_status lie_sequence_configure_prefill(lie_sequence *s, uint32_t chunk,
    const unsigned char scope[32], lie_error *e) {
    lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    status = lie_sequence_check_prefill_options(chunk, s->model->plan.session.max_rows, scope, e);
    const lie_sequence_setup_state state = setup(s);
    if (status == LIE_OK)
        status = lie_sequence_check_prefill_setup(&state, e);
    if (status == LIE_OK)
        lie_sequence_control_configure_prefill(&s->control, chunk, scope);
    return status;
}

lie_status lie_sequence_terminal_token(lie_sequence *s, int32_t *out, lie_error *e) {
    const lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    if (!out)
        return lie_deepseek41_error(e, LIE_INVALID, "Missing DeepSeek V4.1 terminal-token output");
    *out = lie_sequence_control_terminal(&s->control);
    return LIE_OK;
}

lie_status lie_sequence_resume_after_terminal(lie_sequence *s, uint32_t position, lie_error *e) {
    const lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    if (s->model->call.id || atomic_load(&s->cancelled) || !s->frontier.usable || !s->logits_valid ||
        !s->control.stopped || s->control.terminal_token < 0 || position != s->frontier.position)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 terminal resume frontier differs");
    s->control.stopped = false;
    s->control.terminal_token = -1;
    return LIE_OK;
}

lie_status lie_sequence_force_next_token(lie_sequence *s, int32_t token, lie_error *e) {
    lie_status status = lie_sequence_check_forced_token_range(token, vocabulary, e);
    if (status == LIE_OK)
        status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    const lie_sequence_frontier frontier = describe(s);
    status = lie_sequence_check_forced_token_frontier(&frontier,
        lie_deepseek41_tokenizer_is_stop(s->model->tokenizer, token), e);
    if (status == LIE_OK && !s->model->call.id)
        lie_sequence_control_force_token(&s->control, token);
    else if (status == LIE_OK)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 call already owns the next token");
    return status;
}

static lie_sampling_row sampling_row(lie_sequence *s) {
    lie_sampling_row row = {.logits = s->logits, .count = vocabulary,
                             .bias = s->bias, .bias_count = s->bias ? vocabulary : 0u};
    const bool history = s->sampling.repeat_penalty != 1.0f ||
        s->sampling.frequency_penalty != 0.0f || s->sampling.presence_penalty != 0.0f;
    if (history) {
        memset(s->recent, 0, vocabulary);
        const uint32_t end = s->frontier.position;
        const uint32_t start = end > s->repeat_last_n ? end - s->repeat_last_n : 0u;
        for (uint32_t i = start; i < end; ++i)
            s->recent[s->history[i]] = 1u;
        row.penalties = s->penalties;
        for (uint32_t id = 0; id < vocabulary; ++id)
            if (s->generated[id] || s->recent[id])
                s->penalties[row.penalty_count++] =
                    (lie_sampling_penalty){id, s->generated[id], s->recent[id]};
    }
    return row;
}

static lie_status logits_query(lie_sequence *s, float *out, size_t cap, size_t *required, lie_error *e) {
    const lie_status status = sequence_owner(s, e);
    if (status != LIE_OK)
        return status;
    if ((!out && cap) || !required || !s->logits_valid || !s->frontier.usable || s->model->call.id)
        return lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 logits are unavailable at this frontier");
    *required = vocabulary;
    return cap < vocabulary ? LIE_BUFFER_SMALL : LIE_OK;
}

lie_status lie_sequence_logits(lie_sequence *s, float *out, size_t cap, size_t *required, lie_error *e) {
    const lie_status status = logits_query(s, out, cap, required, e);
    if (status == LIE_OK)
        memcpy(out, s->logits, (size_t)vocabulary * sizeof(*out));
    return status;
}

lie_status lie_sequence_sampling_logits(lie_sequence *s, float *out, size_t cap, size_t *required, lie_error *e) {
    const lie_status status = logits_query(s, out, cap, required, e);
    if (status != LIE_OK)
        return status;
    const lie_sampling_row row = sampling_row(s);
    size_t index = 0;
    for (uint32_t id = 0; id < vocabulary; ++id) {
        const lie_sampling_penalty *p = index < row.penalty_count && row.penalties[index].token == id
            ? &row.penalties[index++] : NULL;
        double logit = s->logits[id];
        if (p)
            logit = lie_sampling_penalize(logit, s->sampling.repeat_penalty, s->sampling.frequency_penalty,
                                         s->sampling.presence_penalty, p->repeated, p->generated_count);
        out[id] = (float)(logit + (s->bias ? s->bias[id] : 0.0f));
    }
    return LIE_OK;
}

static lie_status sample(lie_sequence *s, lie_deepseek41_call *call, lie_error *e) {
    if (s->control.forced_token >= 0) {
        call->token = s->control.forced_token;
        return LIE_OK;
    }
    const lie_sampling_row row = sampling_row(s);
    uint32_t chosen = 0;
    lie_sampling_status rc;
    if (s->sampling.temperature == 0.0f)
        rc = lie_sampling_greedy(&row, &s->sampling, &chosen);
    else {
        lie_sampling_workspace work = {.entries = s->probabilities, .capacity = vocabulary};
        size_t count = 0;
        rc = lie_sampling_build(&row, &s->sampling, &work, &count);
        if (rc == LIE_SAMPLING_OK)
            rc = lie_sampling_draw(work.entries, count, &call->rng, &chosen);
    }
    if (rc != LIE_SAMPLING_OK)
        return lie_deepseek41_error(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 sampling has no usable distribution");
    call->token = (int32_t)chosen;
    return LIE_OK;
}

static lie_status region_begin(lie_model *m, const lie_region_call *request, uint64_t *out, lie_error *e) {
    if (!m->admitted || !request || !out || *out || request->rows != 1u ||
        !m->sequence || request->sequences[0] != m->sequence || (unsigned)request->phase > LIE_REGION_DECODE)
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 region call");
    if (m->call.id)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 region slot is occupied");
    if (m->generation == UINT64_MAX)
        return lie_deepseek41_error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 region identity exhausted");
    lie_sequence *s = m->sequence;
    lie_deepseek41_call *c = &m->call;
    *c = (lie_deepseek41_call){
        .sequence = s, .frontier = s->frontier, .rng = s->rng, .token = -1,
        .prefill = request->phase == LIE_REGION_PREFILL, .cancelled = atomic_load(&s->cancelled)
    };
    lie_status rc = LIE_OK;
    if (!c->cancelled) {
        const lie_sequence_frontier frontier = describe(s);
        if (c->prefill) {
            const uint32_t chunk = lie_sequence_control_chunk(&s->control, m->plan.session.max_rows);
            rc = lie_sequence_check_prefill(&frontier, s->history, frontier.position,
                                             request->prefix, request->prefix_count, chunk, e);
            if (rc == LIE_OK) {
                c->input = request->prefix + frontier.position;
                c->rows = (uint32_t)(request->prefix_count - frontier.position);
                if (!c->rows && !s->logits_valid)
                    rc = lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 prefix has no logits");
            }
        } else if (!s->logits_valid || !frontier.valid || frontier.stopped || frontier.position >= frontier.context) {
            rc = lie_deepseek41_error(e, LIE_INVALID, "DeepSeek V4.1 decode frontier is unavailable");
        } else {
            rc = sample(s, c, e);
            c->stop = rc == LIE_OK && s->control.stop_at_eos &&
                lie_deepseek41_tokenizer_is_stop(m->tokenizer, c->token);
            c->input = &c->token;
            c->rows = 1u;
        }
        if (rc == LIE_CANCELLED) {
            c->cancelled = true;
            rc = LIE_OK;
        } else if (rc == LIE_OK && c->rows && !c->stop) {
            rc = lie_deepseek41_gpu_forward_begin(m->gpu, &c->frontier, c->input,
                                                   c->rows, c->prefill, &c->forward, e);
        }
    }
    if (rc != LIE_OK) {
        *c = (lie_deepseek41_call){0};
        return rc;
    }
    c->id = ++m->generation;
    *out = c->id;
    return LIE_OK;
}

static lie_deepseek41_call *lookup(lie_model *m, uint64_t id, lie_error *e) {
    if (id && m->call.id == id)
        return &m->call;
    (void)lie_deepseek41_error(e, LIE_INVALID, "Stale DeepSeek V4.1 region call");
    return NULL;
}

static lie_status region_next(lie_model *m, uint64_t id, lie_region_region *out, lie_error *e) {
    const lie_deepseek41_call *c = lookup(m, id, e);
    if (!c || !out)
        return LIE_INVALID;
    if (c->forward)
        return lie_deepseek41_forward_next(c->forward, out, e);
    *out = (lie_region_region){.serial = 1u, .complete = 1u};
    return LIE_OK;
}

static lie_status region_submit(lie_model *m, uint64_t id, uint64_t serial, uint32_t start,
    uint32_t count, const lie_expert_view *view, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    return c ? lie_deepseek41_forward_submit(c->forward, serial, start, count, view, e) : LIE_INVALID;
}

static lie_status region_poll(lie_model *m, uint64_t id, uint64_t serial, uint32_t start,
    uint32_t *done, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    if (!c || !done)
        return LIE_INVALID;
    bool ready = false;
    const lie_status status = lie_deepseek41_forward_poll(c->forward, serial, start, &ready, e);
    if (status == LIE_OK)
        *done = ready;
    return status;
}

static lie_status region_advance(lie_model *m, uint64_t id, uint64_t serial, uint32_t start,
    uint32_t count, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    return c ? lie_deepseek41_forward_advance(c->forward, serial, start, count, e) : LIE_INVALID;
}

static lie_status region_finish(lie_model *m, uint64_t id, lie_region_result *out, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    if (!c || !out || c->finished)
        return LIE_INVALID;
    lie_sequence *s = c->sequence;
    lie_region_result result = {.status = LIE_OK, .rows = 1u, .position = s->frontier.position};
    if (c->cancelled || atomic_load(&s->cancelled)) {
        result.status = LIE_CANCELLED;
    } else if (c->stop) {
        lie_sequence_control_begin_sampling(&s->control);
        lie_sequence_control_complete_decode(&s->control, true);
        s->control.terminal_token = c->token;
        s->rng = c->rng;
        result.decode[0] = (lie_decode_outcome){
            .status = LIE_OK, .result = {.token = c->token, .stop = 1u, .position = s->frontier.position}
        };
    } else if (c->forward) {
        const float *logits = NULL;
        const lie_status status = lie_deepseek41_forward_finish(c->forward, &logits, e);
        if (status != LIE_OK)
            return status;
        memcpy(s->history + s->frontier.position, c->input, (size_t)c->rows * sizeof(*s->history));
        memcpy(s->logits, logits, (size_t)vocabulary * sizeof(*s->logits));
        s->logits_valid = true;
        s->frontier = c->frontier;
        s->frontier.busy = false;
        result.position = s->frontier.position;
        if (c->prefill)
            lie_sequence_control_begin_prefill(&s->control);
        else {
            lie_sequence_control_begin_sampling(&s->control);
            lie_sequence_control_complete_decode(&s->control, false);
            s->rng = c->rng;
            if (s->generated)
                ++s->generated[c->token];
            result.decode[0] = (lie_decode_outcome){
                .status = LIE_OK, .result = {.token = c->token, .emitted = 1u, .position = s->frontier.position}
            };
        }
    } else if (c->prefill) {
        lie_sequence_control_begin_prefill(&s->control);
    }
    c->finished = true;
    *out = result;
    return LIE_OK;
}

static lie_status region_cancel(lie_model *m, uint64_t id, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    if (!c)
        return LIE_INVALID;
    c->cancelled = true;
    lie_deepseek41_forward_cancel(c->forward);
    return LIE_OK;
}

static lie_status region_release(lie_model *m, uint64_t id, lie_error *e) {
    lie_deepseek41_call *c = lookup(m, id, e);
    if (!c)
        return LIE_INVALID;
    lie_sequence *s = c->sequence;
    c->sequence = NULL;
    c->input = NULL;
    const lie_status status = lie_deepseek41_forward_close(&c->forward, e);
    if (s && (status != LIE_OK || !c->frontier.usable))
        s->frontier.usable = false;
    if (status == LIE_OK)
        *c = (lie_deepseek41_call){0};
    return status;
}

static lie_status region_admit(lie_model *m, lie_error *e) {
    const lie_status status = lie_deepseek41_gpu_admit(m->gpu, e);
    m->admitted = status == LIE_OK;
    return status;
}

static lie_status region_progress(lie_model *m, lie_error *e) {
    return lie_deepseek41_gpu_progress(m->gpu, e);
}

static lie_status region_drain(lie_model *m, lie_error *e) {
    lie_status status = lie_deepseek41_gpu_drain(m->gpu, e);
    if (status == LIE_OK && m->call.forward)
        status = lie_deepseek41_forward_drain(m->call.forward, e);
    return status;
}

lie_status lie_deepseek41_execution_bind(lie_model *m, lie_region_api *api,
    lie_region_resources *resources, lie_error *e) {
    if (!api || api->abi_version != LIE_REGION_EXECUTION_ABI || api->struct_bytes != sizeof(*api) ||
        !resources || resources->abi_version != LIE_REGION_EXECUTION_ABI ||
        resources->struct_bytes != sizeof(*resources))
        return lie_deepseek41_error(e, LIE_INVALID, "Invalid DeepSeek V4.1 region API output");
    const lie_status status = lie_deepseek41_gpu_regions(m->gpu, resources, e);
    if (status != LIE_OK)
        return status;
    *api = (lie_region_api){
        .abi_version = LIE_REGION_EXECUTION_ABI, .struct_bytes = sizeof(*api),
        .ready_fd = lie_deepseek41_gpu_fd(m->gpu),
        .admit = region_admit, .begin = region_begin, .next = region_next, .submit = region_submit,
        .poll = region_poll, .advance = region_advance, .finish = region_finish, .cancel = region_cancel,
        .release = region_release, .progress = region_progress, .drain = region_drain
    };
    return LIE_OK;
}

lie_status lie_deepseek41_execution_close(lie_model *m, lie_error *e) {
    if (!m->call.id)
        return LIE_OK;
    lie_status status = region_drain(m, e);
    if (status == LIE_OK)
        status = region_release(m, m->call.id, e);
    return status;
}
