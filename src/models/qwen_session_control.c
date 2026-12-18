/* SPDX-License-Identifier: MIT */
/* Original selected Qwen Reset/Sync/Evaluate/Feed sequencing, MIT provenance. */
#include "lie/qwen_session_control.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}
static bool reset_operations(const lie_qwen_session_control_operations *ops) {
    return ops && ops->reset_device && ops->reset_policy && ops->rewind;
}
lie_status lie_qwen_session_reset(lie_qwen_session_host *host,
    const lie_qwen_session_control_operations *ops, void *context,
    lie_error *error) {
    if (!host || !reset_operations(ops)) return fail(error, "Invalid Qwen session reset binding");
    host->valid = false;
    lie_status status = ops->reset_device(context, error);
    if (status != LIE_OK) return status;
    lie_session_buffer_clear(&host->tokens);
    lie_qwen_prompt_lookup_clear(host->prompt_lookup);
    lie_qwen_mtp_vocab_reset(host->mtp_vocab);
    host->hidden_base = 0;
    status = ops->reset_policy(context, error);
    if (status != LIE_OK) return status;
    status = ops->rewind(context, error);
    if (status != LIE_OK) return status;
    host->valid = true;
    return LIE_OK;
}
static lie_status feed(lie_qwen_session_host *host,
    const lie_qwen_session_execution *execution, const int32_t *tokens,
    size_t count, bool prefill, lie_error *error) {
    const lie_qwen_session_control_operations *ops = execution->operations;
    for (size_t off = 0; off < count; off += execution->chunk_tokens) {
        size_t n = count - off;
        if (n > execution->chunk_tokens) n = execution->chunk_tokens;
        const int32_t *chunk = tokens + off;
        /* A full predictor cache needs the preceding frontier before the
         * target advances. A decode-only predictor stays cold in prefill. */
        if (execution->mtp && host->tokens.count &&
            (!prefill || execution->mtp_prefill_cache)) {
            lie_status status = ops->catch_up(execution->context, chunk[0], error);
            if (status != LIE_OK) return status;
        }
        lie_status status = ops->forward(execution->context, chunk, n, prefill,
            host->logits.data, error);
        if (status != LIE_OK) return status;
        size_t kept = n < execution->kept_hidden_rows ? n : execution->kept_hidden_rows;
        host->hidden_base = (uint32_t)(host->tokens.count + n - kept);
        status = lie_session_buffer_append(&host->tokens, chunk, n);
        if (status != LIE_OK) {
            if (execution->result) execution->result->host_storage_status = status;
            if (error) snprintf(error->message, sizeof(error->message), "%s",
                "Cannot append Qwen session host history after forward");
            return LIE_BACKEND_FAILED;
        }
    }
    return LIE_OK;
}
static bool bound(const lie_qwen_session_host *host,
    const lie_qwen_session_execution *execution) {
    return host && execution && reset_operations(execution->operations) &&
        execution->operations->forward && (!execution->mtp || execution->operations->catch_up) &&
        execution->context_tokens && execution->chunk_tokens &&
        host->tokens.type == LIE_SESSION_STORAGE_I32 && host->logits.type == LIE_SESSION_STORAGE_F32;
}
lie_status lie_qwen_session_sync(lie_qwen_session_host *host,
    const lie_qwen_session_execution *execution, const int32_t *prompt,
    size_t count, lie_error *error) {
    if (execution && execution->result) execution->result->host_storage_status = LIE_OK;
    if (!count) return fail(error, "prompt is empty");
    if (!bound(host, execution) || !prompt) return fail(error, "Invalid Qwen session execution binding");
    if (count > execution->context_tokens) return fail(error, "prompt exceeds the session context");
    /* A fully reused prefix is still a new request. Keep its committed index,
     * but refuse copying at the first decode step and reset the resume cursor. */
    lie_qwen_prompt_lookup_begin_request(host->prompt_lookup);
    if (!host->valid) {
        lie_status status = lie_qwen_session_reset(host, execution->operations, execution->context, error);
        if (status != LIE_OK) return status;
    }
    size_t common = 0;
    const int32_t *history = host->tokens.data;
    while (common < host->tokens.count && common < count && history[common] == prompt[common])
        ++common;
    if (common == count && common == host->tokens.count) return LIE_OK;
    if (common != host->tokens.count) {
        lie_status status = lie_qwen_session_reset(host, execution->operations, execution->context, error);
        if (status != LIE_OK) return status;
        common = 0;
    }
    host->valid = false;
    lie_status status = feed(host, execution, prompt + common, count - common, true, error);
    host->valid = status == LIE_OK;
    return status;
}
lie_status lie_qwen_session_evaluate(lie_qwen_session_host *host,
    const lie_qwen_session_execution *execution, int32_t token, lie_error *error) {
    if (execution && execution->result) execution->result->host_storage_status = LIE_OK;
    if (!host) return fail(error, "Invalid Qwen session execution binding");
    if (!host->valid) return fail(error, "session needs a successful Sync after a failed operation");
    if (!bound(host, execution)) return fail(error, "Invalid Qwen session execution binding");
    if (host->tokens.count >= execution->context_tokens) return fail(error, "session context is full");
    host->valid = false;
    lie_status status = feed(host, execution, &token, 1, false, error);
    host->valid = status == LIE_OK;
    return status;
}
lie_status lie_qwen_session_decode(lie_qwen_session_host *host,
    const lie_qwen_session_decode_operations *ops, void *context,
    lie_error *error) {
    if (!host || !host->valid)
        return fail(error, "session needs a successful Sync after a failed operation");
    if (!ops || !ops->prepare || !ops->forward || !ops->finish)
        return fail(error, "Invalid Qwen decode binding");
    host->valid = false;
    bool has_work = false;
    lie_status status = ops->prepare(context, &has_work, error);
    if (status != LIE_OK) return status;
    if (!has_work) {
        host->valid = true;
        return LIE_OK;
    }
    status = ops->forward(context, error);
    if (status != LIE_OK) return status;
    status = ops->finish(context, error);
    host->valid = status == LIE_OK;
    return status;
}
lie_status lie_qwen_decode_commit(lie_qwen_session_host *host,
    lie_qwen_mtp_length *length, const lie_qwen_decode_commit_plan *plan,
    lie_qwen_decode_commit_leaf leaf, void *context, lie_error *error) {
    if (!host || !length || !plan || !leaf || !plan->chain ||
        !plan->chain_count || !plan->keep || plan->keep > plan->chain_count ||
        (!plan->speculative && (plan->chain_count != 1 || plan->keep != 1)) ||
        (plan->correction_replayed && (!plan->speculative ||
            !plan->has_correction || plan->stop)))
        return fail(error, "Invalid Qwen decode commit binding");
    lie_qwen_prompt_copy_observation copy = {0};
    if (plan->copied) {
        if (!plan->speculative || !host->prompt_lookup || !host->tokens.data ||
            lie_qwen_prompt_lookup_indexed(host->prompt_lookup) > host->tokens.count ||
            plan->chain_count > 8 || plan->copied >= plan->chain_count ||
            plan->lookup_start > lie_qwen_prompt_lookup_indexed(host->prompt_lookup) ||
            plan->copied > lie_qwen_prompt_lookup_indexed(host->prompt_lookup) - plan->lookup_start)
            return fail(error, "Invalid Qwen verified copy source");
        const int32_t *source = (const int32_t *)host->tokens.data + plan->lookup_start;
        const int32_t *tail = plan->chain + plan->chain_count - plan->copied;
        if (memcmp(source, tail, plan->copied * sizeof(*source)) != 0)
            return fail(error, "Qwen verified copy differs from committed source");
        lie_status status = lie_qwen_prompt_lookup_observation((uint32_t)plan->chain_count,
            (uint32_t)plan->keep, plan->copied, plan->stop, &copy, error);
        if (status != LIE_OK) return status;
    }
    if (!plan->speculative) lie_qwen_mtp_length_observe_ar_token(length);
    host->hidden_base = plan->base;
    lie_status status = lie_session_buffer_append(&host->tokens,
        plan->chain, plan->keep);
    if (status != LIE_OK) return status;
    if (plan->correction_replayed) {
        status = lie_session_buffer_append(&host->tokens,
            &plan->correction, 1);
        if (status != LIE_OK) return status;
    }
    if (!plan->speculative) {
        status = leaf(context, LIE_QWEN_DECODE_ACCEPT, plan->chain, 1, error);
        if (status != LIE_OK) return status;
    }
    status = leaf(context, LIE_QWEN_DECODE_RESULT,
        plan->chain, plan->keep, error);
    if (status != LIE_OK) return status;
    if (plan->correction_replayed) {
        status = leaf(context, LIE_QWEN_DECODE_ACCEPT,
            &plan->correction, 1, error);
        if (status != LIE_OK) return status;
        status = leaf(context, LIE_QWEN_DECODE_RESULT_APPEND,
            &plan->correction, 1, error);
        if (status != LIE_OK) return status;
    }
    if (!plan->speculative) return LIE_OK;
    host->statistics.cycles += 1;
    host->statistics.drafted += plan->chain_count - 1;
    host->statistics.accepted += plan->keep - 1;
    if (plan->copied) {
        host->statistics.copied += plan->copied;
        host->statistics.copied_accepted += copy.copied_accepted;
        status = lie_qwen_prompt_lookup_observe(host->prompt_lookup, plan->lookup_start,
            plan->copied, copy.copied_accepted, error);
        if (status != LIE_OK) return status; /* Prevalidated before publication. */
        lie_qwen_mtp_length_observe(length, copy.policy_accepted, copy.policy_proposed, plan->base);
    } else {
        lie_qwen_mtp_length_observe(length, plan->keep - 1,
            plan->stop ? plan->keep - 1 : plan->chain_count - 1, plan->base);
    }
    status = leaf(context, LIE_QWEN_DECODE_REWIND, NULL, 0, error);
    if (status != LIE_OK) return status;
    if (plan->has_correction && !plan->correction_replayed)
        return leaf(context, LIE_QWEN_DECODE_DEFER,
            &plan->correction, 1, error);
    return LIE_OK;
}
/* All copy IDs are selected by the C17 owner. The leaf lends only the
 * pending record/proposal projection, preserving donor partial-failure order. */
static lie_status append_copy(lie_qwen_decode_prepare_state *state,
    lie_qwen_decode_lookup *lookup, uint32_t minimum,
    lie_qwen_decode_prepare_leaf leaf, void *context, lie_error *error) {
    lie_qwen_prompt_copy_plan plan;
    lie_status status = lie_qwen_prompt_lookup_copy_plan(lookup->owner,
        lookup->committed, lookup->count, lookup->chain->data, lookup->chain->count,
        lookup->cap, minimum, state->sampled, state->stop_at_eos,
        lookup->is_stop, lookup->stop_context, &plan, error);
    if (status != LIE_OK || !plan.copied) return status;
    for (uint32_t i = 0; i < plan.copied; ++i) {
        size_t count = lookup->chain->count;
        state->copy_token = lookup->committed[plan.source_start + i];
        status = leaf(context, LIE_QWEN_PREPARE_COPY_APPEND, state, error);
        if (status != LIE_OK) return status;
        if (lookup->chain->count != count + 1 || !lookup->chain->data ||
            ((const int32_t *)lookup->chain->data)[count] != state->copy_token)
            return fail(error, "Invalid Qwen copied pending append");
    }
    lookup->copied = plan.copied;
    lookup->source_start = plan.source_start;
    state->width = plan.width;
    return LIE_OK;
}
static lie_status prepare_lookup_body(lie_qwen_decode_prepare_state *state,
    lie_qwen_decode_lookup *lookup, uint32_t cap,
    lie_qwen_decode_prepare_leaf leaf, void *context, lie_error *error) {
    lie_status status = leaf(context, LIE_QWEN_PREPARE_LOOKUP_MODE, state, error);
    if (status != LIE_OK) return status;
    status = leaf(context, LIE_QWEN_PREPARE_INIT_PENDING, state, error);
    if (status != LIE_OK) return status;
    if (lookup->chain->count != 1 || !lookup->chain->data ||
        *(const int32_t *)lookup->chain->data != state->anchor)
        return fail(error, "Invalid Qwen lookup anchor binding");
    bool eligible = false;
    status = lie_qwen_prompt_lookup_step(lookup->owner, state->base, &eligible, error);
    if (status != LIE_OK) return status;
    lookup->cap = eligible ? cap : 0;
    if (eligible) {
        status = lie_qwen_prompt_lookup_extend(lookup->owner, lookup->committed,
            lookup->count, state->sampled, error);
        if (status != LIE_OK) return status;
    }
    if (!state->sampled) {
        status = append_copy(state, lookup, 3, leaf, context, error);
        if (status != LIE_OK) return status;
        if (lookup->copied) {
            if (!state->defer_head) {
                status = leaf(context, LIE_QWEN_PREPARE_CATCH_UP_NO_HEAD, state, error);
                if (status != LIE_OK) return status;
            }
            return leaf(context, LIE_QWEN_PREPARE_LOOKUP_READY, state, error);
        }
    }
    /* A sampled request always obtains a neural proposal first. Head mapping
     * is needed only after the pure greedy-copy opportunity has missed. */
    status = leaf(context, LIE_QWEN_PREPARE_SAMPLE_MODE, state, error);
    if (status != LIE_OK) return status;
    if (!state->defer_head) {
        status = leaf(context, LIE_QWEN_PREPARE_CATCH_UP, state, error);
        if (status != LIE_OK) return status;
        status = leaf(context, LIE_QWEN_PREPARE_REFRESH_DRAFT, state, error);
        if (status != LIE_OK) return status;
        while (lookup->chain->count < state->width) {
            size_t count = lookup->chain->count;
            status = leaf(context, LIE_QWEN_PREPARE_APPEND_DRAFT, state, error);
            if (status != LIE_OK) return status;
            if (lookup->chain->count != count + 1 || !lookup->chain->data)
                return fail(error, "Invalid Qwen neural pending append");
            if (state->stop_at_eos) {
                bool stop = false;
                status = lookup->is_stop(lookup->stop_context,
                    ((const int32_t *)lookup->chain->data)[count], &stop, error);
                if (status != LIE_OK) return status;
                if (stop) { state->width = lookup->chain->count; break; }
            }
            status = append_copy(state, lookup, 1, leaf, context, error);
            if (status != LIE_OK) return status;
            if (lookup->copied) break;
            if (lookup->chain->count < state->width) {
                status = leaf(context, LIE_QWEN_PREPARE_MTP_FORWARD, state, error);
                if (status != LIE_OK) return status;
            }
        }
    }
    return leaf(context, LIE_QWEN_PREPARE_LOOKUP_READY, state, error);
}
static lie_status decode_prepare(lie_qwen_mtp_length *length,
    lie_qwen_decode_prepare_state *state, lie_qwen_decode_prepare_leaf leaf,
    void *context, lie_qwen_decode_lookup *lookup, lie_error *error) {
    if (!length || !state || !leaf)
        return fail(error, "Invalid Qwen decode prepare binding");
    if (!state->has_result || !state->max_tokens || !state->history_tokens)
        return fail(error,
            "decode needs an output, a positive budget and a synced prompt");
    lie_status status = leaf(context, LIE_QWEN_PREPARE_RESET_RESULT,
        state, error);
    if (status != LIE_OK) return status;
    status = leaf(context, LIE_QWEN_PREPARE_FACTS, state, error);
    if (status != LIE_OK) return status;
    if (lookup && (state->context_tokens < state->history_tokens ||
        state->context_tokens > lie_qwen_prompt_lookup_capacity(lookup->owner)))
        return fail(error, "Invalid Qwen lookup execution context");
    size_t room = state->context_tokens - state->history_tokens;
    size_t cap = state->max_tokens < room ? state->max_tokens : room;
    if (cap > state->max_speculative) cap = state->max_speculative;
    if (lookup && cap > 8)
        return fail(error, "Qwen lookup verification exceeds eight rows");
    state->width = cap;
    if (state->mtp_enabled && cap > 1) {
        const uint32_t budget = (uint32_t)(cap - 1);
        uint32_t drafts = state->has_batch_drafts
            ? (state->batch_drafts < budget ? state->batch_drafts : budget)
            : lie_qwen_mtp_length_choose(length, budget,
                (uint32_t)state->history_tokens);
        state->width = 1 + drafts;
    }
    if (!state->width)
        return leaf(context, LIE_QWEN_PREPARE_MARK_STOP, state, error);
    status = leaf(context, LIE_QWEN_PREPARE_DRAW_ANCHOR, state, error);
    if (status != LIE_OK) return status;
    if (state->stop_at_eos) {
        status = leaf(context, LIE_QWEN_PREPARE_CHECK_STOP, state, error);
        if (status != LIE_OK) return status;
        if (state->stop)
            return leaf(context, LIE_QWEN_PREPARE_MARK_STOP, state, error);
    }
    state->base = (uint32_t)state->history_tokens;
    state->sampled = false;
    state->gpu_greedy = false;
    if (!state->mtp_enabled || state->width < 2) {
        if (state->mtp_enabled && !state->defer_head &&
            !length->ds4_cycle_enabled) {
            status = leaf(context, LIE_QWEN_PREPARE_CATCH_UP, state, error);
            if (status != LIE_OK) return status;
        }
        return leaf(context, LIE_QWEN_PREPARE_INIT_PENDING, state, error);
    }
    if (lookup) return prepare_lookup_body(state, lookup, (uint32_t)cap, leaf, context, error);
    status = leaf(context, LIE_QWEN_PREPARE_SAMPLE_MODE, state, error);
    if (status != LIE_OK) return status;
    if (!state->defer_head) {
        status = leaf(context, LIE_QWEN_PREPARE_CATCH_UP, state, error);
        if (status != LIE_OK) return status;
    }
    status = leaf(context, LIE_QWEN_PREPARE_INIT_PENDING, state, error);
    if (status != LIE_OK || state->defer_head) return status;
    for (size_t count = 1; count < state->width;) {
        status = leaf(context, LIE_QWEN_PREPARE_APPEND_DRAFT, state, error);
        if (status != LIE_OK) return status;
        ++count;
        if (count < state->width) {
            status = leaf(context, LIE_QWEN_PREPARE_MTP_FORWARD, state, error);
            if (status != LIE_OK) return status;
        }
    }
    return LIE_OK;
}
lie_status lie_qwen_decode_prepare(lie_qwen_mtp_length *length,
    lie_qwen_decode_prepare_state *state, lie_qwen_decode_prepare_leaf leaf,
    void *context, lie_error *error) {
    return decode_prepare(length, state, leaf, context, NULL, error);
}
lie_status lie_qwen_decode_prepare_lookup(lie_qwen_mtp_length *length,
    lie_qwen_decode_prepare_state *state, lie_qwen_decode_lookup *lookup,
    lie_qwen_decode_prepare_leaf leaf, void *context, lie_error *error) {
    if (!state || !lookup || !lookup->owner || !lookup->chain ||
        lookup->chain->type != LIE_SESSION_STORAGE_I32 ||
        lookup->count != state->history_tokens || (lookup->count && !lookup->committed) ||
        lookup->count > lie_qwen_prompt_lookup_capacity(lookup->owner) ||
        (state->stop_at_eos && !lookup->is_stop))
        return fail(error, "Invalid Qwen decode lookup binding");
    lookup->cap = lookup->source_start = lookup->copied = 0;
    return decode_prepare(length, state, leaf, context, lookup, error);
}
lie_status lie_qwen_decode_verify(lie_qwen_decode_verify_state *state,
    lie_qwen_decode_verify_leaf leaf, void *context, lie_error *error) {
    if (!state || !leaf || !state->chain || !state->chain_count)
        return fail(error, "Invalid Qwen decode verification binding");
    state->keep = 1;
    state->stop = false;
    state->has_correction = false;
    state->token = state->chain[0];
    lie_status status = leaf(context, LIE_QWEN_VERIFY_ACCEPT_ANCHOR,
        state, error);
    if (status != LIE_OK) return status;
    if (state->gpu_greedy) {
        status = leaf(context, LIE_QWEN_VERIFY_GREEDY_BATCH, state, error);
        if (status != LIE_OK) return status;
    }
    while (state->keep < state->chain_count) {
        if (state->gpu_greedy) {
            status = leaf(context, LIE_QWEN_VERIFY_GREEDY_ITEM, state, error);
            if (status != LIE_OK) return status;
            if (!isfinite(state->value))
                return fail(error, "logit distribution contains no finite values");
            status = leaf(context, LIE_QWEN_VERIFY_CHECK_STOP, state, error);
            if (status != LIE_OK || state->stop) return status;
            if (state->token != state->chain[state->keep]) break;
            status = leaf(context, LIE_QWEN_VERIFY_ACCEPT_TOKEN, state, error);
            if (status != LIE_OK) return status;
            ++state->keep;
            continue;
        }
        if (state->sampled) {
            status = leaf(context, LIE_QWEN_VERIFY_SAMPLED_ITEM, state, error);
            if (status != LIE_OK) return status;
            status = leaf(context, LIE_QWEN_VERIFY_CHECK_STOP, state, error);
            if (status != LIE_OK || state->stop) return status;
            if (!state->accepted) {
                state->correction = state->token;
                state->has_correction = true;
                break;
            }
            status = leaf(context, LIE_QWEN_VERIFY_ACCEPT_TOKEN, state, error);
            if (status != LIE_OK) return status;
            ++state->keep;
            continue;
        }
        status = leaf(context, LIE_QWEN_VERIFY_DETERMINISTIC_ITEM,
            state, error);
        if (status != LIE_OK) return status;
        if (state->decision != LIE_QWEN_VERIFY_ACCEPT) {
            state->stop = state->decision == LIE_QWEN_VERIFY_STOP;
            break;
        }
        ++state->keep;
    }
    return LIE_OK;
}
lie_status lie_qwen_decode_finish(lie_qwen_session_host *host,
    lie_qwen_mtp_length *length, lie_qwen_decode_finish_state *state,
    lie_qwen_decode_verify_leaf verify, void *verify_context,
    lie_qwen_decode_finish_leaf finish, void *finish_context,
    lie_qwen_decode_commit_leaf commit, void *commit_context,
    lie_error *error) {
    if (!host || !length || !state || !state->chain || !state->chain_count ||
        !commit || (state->speculative && (!verify || !finish)))
        return fail(error, "Invalid Qwen decode finish binding");
    state->keep = 1;
    state->stop = false;
    state->has_correction = false;
    state->correction_replayed = false;
    state->commit_attempted = false;
    if (state->speculative) {
        lie_qwen_decode_verify_state verification = {
            .chain = state->chain,
            .chain_count = state->chain_count,
            .gpu_greedy = state->gpu_greedy,
            .sampled = state->sampled
        };
        lie_status status = lie_qwen_decode_verify(&verification, verify,
            verify_context, error);
        if (status != LIE_OK) return status;
        state->keep = verification.keep;
        state->stop = verification.stop;
        state->has_correction = verification.has_correction;
        state->correction = verification.correction;
        status = finish(finish_context, LIE_QWEN_FINISH_SET_STOP,
            state, error);
        if (status != LIE_OK) return status;
        status = finish(finish_context, LIE_QWEN_FINISH_ROLLBACK,
            state, error);
        if (status != LIE_OK) return status;
        if (!state->gpu_verification) {
            status = finish(finish_context, LIE_QWEN_FINISH_COPY_LOGITS,
                state, error);
            if (status != LIE_OK) return status;
        }
        if (state->sampled && state->has_correction &&
            state->eager_correction) {
            status = finish(finish_context,
                LIE_QWEN_FINISH_REPLAY_CORRECTION, state, error);
            if (status != LIE_OK) return status;
            state->correction_replayed = true;
        }
    }
    const lie_qwen_decode_commit_plan plan = {
        state->chain, state->chain_count, state->keep, state->base,
        state->speculative, state->stop, state->has_correction,
        state->correction_replayed, state->correction,
        state->lookup_start, state->copied
    };
    state->commit_attempted = true;
    return lie_qwen_decode_commit(host, length, &plan, commit,
        commit_context, error);
}
lie_status lie_qwen_draft_replay(const lie_qwen_session_host *host,
    uint32_t mtp_position, int32_t next_token, lie_session_buffer *scratch,
    int32_t *hidden_row, lie_error *error) {
    if (!host || !scratch || !hidden_row ||
        host->tokens.type != LIE_SESSION_STORAGE_I32 ||
        scratch->type != LIE_SESSION_STORAGE_I32 ||
        (host->tokens.count && !host->tokens.data))
        return fail(error, "Invalid Qwen draft replay binding");
    if (mtp_position >= host->tokens.count) return LIE_OK;
    if (mtp_position < host->hidden_base)
        return fail(error, "draft block fell behind the kept hidden rows");
    const size_t begin = (size_t)mtp_position + 1;
    const size_t count = host->tokens.count - begin;
    const int32_t *history = host->tokens.data;
    lie_status status = lie_session_buffer_assign(scratch,
        count ? history + begin : NULL, count);
    if (status != LIE_OK) return status;
    status = lie_session_buffer_append(scratch, &next_token, 1);
    if (status != LIE_OK) return status;
    *hidden_row = (int32_t)(mtp_position - host->hidden_base);
    return LIE_OK;
}
lie_status lie_qwen_pending_chain_begin(lie_session_buffer *chain,
    int32_t anchor, lie_error *error) {
    if (!chain || chain->type != LIE_SESSION_STORAGE_I32)
        return fail(error, "Invalid Qwen pending chain binding");
    return lie_session_buffer_assign(chain, &anchor, 1);
}
lie_status lie_qwen_pending_chain_append(lie_session_buffer *chain,
    int32_t draft, lie_error *error) {
    if (!chain || chain->type != LIE_SESSION_STORAGE_I32 || !chain->count)
        return fail(error, "Invalid Qwen pending chain binding");
    return lie_session_buffer_append(chain, &draft, 1);
}
void lie_qwen_pending_capture_rng(lie_qwen_pending_decode_state *state,
    uint64_t word) {
    if (state) state->draft_rng = word;
}
void lie_qwen_pending_begin_plain(lie_qwen_pending_decode_state *state,
    uint32_t base) {
    if (state) state->base = base;
}
void lie_qwen_pending_begin_speculative(lie_qwen_pending_decode_state *state,
    uint32_t base, size_t width, int32_t draft, bool sampled,
    bool gpu_greedy) {
    if (!state) return;
    state->draft = draft;
    state->width = width;
    state->base = base;
    state->speculative = true;
    state->sampled = sampled;
    state->gpu_greedy = gpu_greedy;
    state->gpu_verification = gpu_greedy;
}
void lie_qwen_pending_set_draft(lie_qwen_pending_decode_state *state,
    int32_t draft) {
    if (state) state->draft = draft;
}
bool lie_qwen_pending_filter_greedy(lie_qwen_pending_decode_state *state,
    size_t chain_count, uint32_t score_bits) {
    /* Gufo 4e65a5962 kMtpBatchDropProbability. Positive finite floats
     * sort by their bit pattern. Reject missing scores and invalid heads. */
    if (!state || !state->speculative || state->sampled ||
        state->gpu_greedy || state->gpu_verification || state->width != 2 ||
        chain_count != 1 || state->draft < 0 ||
        !score_bits || score_bits > UINT32_C(0x3f800000)) return false;
    if (score_bits < UINT32_C(0x3f19999a)) {
        /* Predictor catch-up already wrote the anchor. Retain its base
         * and take the ordinary target path, without a second head round. */
        *state = (lie_qwen_pending_decode_state){.base = state->base, .width = 1};
    }
    return true;
}
bool lie_qwen_pending_more(const lie_qwen_pending_decode_state *state,
    size_t chain_count) {
    return state && state->speculative && chain_count < state->width;
}
lie_status lie_qwen_batch_evaluate_publish(lie_qwen_session_host *host,
    int32_t token, lie_error *error) {
    if (!host || host->tokens.type != LIE_SESSION_STORAGE_I32 ||
        (host->tokens.count && !host->tokens.data))
        return fail(error, "Invalid Qwen batch evaluate binding");
    host->hidden_base = (uint32_t)host->tokens.count;
    return lie_session_buffer_append(&host->tokens, &token, 1);
}
static lie_status snapshot_restore_commit(lie_qwen_session_host *host,
    lie_qwen_mtp_length *policy, const lie_qwen_mtp_length *restored_policy,
    lie_session_buffer *staged_tokens, lie_session_buffer *staged_logits,
    uint32_t position, uint32_t hidden_rows,
    const lie_qwen_prompt_lookup_state *lookup, lie_error *error) {
    if (!host || !policy || !restored_policy || !staged_tokens ||
        !staged_logits || staged_tokens == &host->tokens ||
        staged_logits == &host->logits ||
        host->tokens.type != LIE_SESSION_STORAGE_I32 ||
        host->logits.type != LIE_SESSION_STORAGE_F32 ||
        staged_tokens->type != LIE_SESSION_STORAGE_I32 ||
        staged_logits->type != LIE_SESSION_STORAGE_F32 ||
        staged_tokens->count != position || hidden_rows > position ||
        (lookup ? (!host->prompt_lookup ||
            position > lie_qwen_prompt_lookup_capacity(host->prompt_lookup) ||
            !lie_qwen_prompt_lookup_state_valid(*lookup, position)) :
            host->prompt_lookup != NULL))
        return fail(error, "Invalid Qwen snapshot restore binding");
    lie_status status = lie_session_buffer_move(&host->tokens, staged_tokens);
    if (status != LIE_OK) return status;
    status = lie_session_buffer_move(&host->logits, staged_logits);
    if (status != LIE_OK) return status;
    host->hidden_base = position - hidden_rows;
    if (lookup) {
        status = lie_qwen_prompt_lookup_restore(host->prompt_lookup, *lookup, position, error);
        if (status != LIE_OK) { host->valid = false; return status; }
    }
    lie_qwen_mtp_vocab_reset(host->mtp_vocab);
    host->draft_token = 0;
    *policy = *restored_policy;
    host->statistics = (lie_qwen_session_stats){0};
    host->valid = true;
    return LIE_OK;
}
lie_status lie_qwen_snapshot_restore_commit(lie_qwen_session_host *host,
    lie_qwen_mtp_length *policy, const lie_qwen_mtp_length *restored_policy,
    lie_session_buffer *tokens, lie_session_buffer *logits,
    uint32_t position, uint32_t hidden_rows, lie_error *error) {
    return snapshot_restore_commit(host, policy, restored_policy, tokens, logits,
        position, hidden_rows, NULL, error);
}
lie_status lie_qwen_snapshot_restore_lookup_commit(lie_qwen_session_host *host,
    lie_qwen_mtp_length *policy, const lie_qwen_mtp_length *restored_policy,
    lie_session_buffer *tokens, lie_session_buffer *logits,
    uint32_t position, uint32_t hidden_rows,
    const lie_qwen_prompt_lookup_state *lookup, lie_error *error) {
    if (!lookup) return fail(error, "Missing Qwen snapshot lookup state");
    return snapshot_restore_commit(host, policy, restored_policy, tokens, logits,
        position, hidden_rows, lookup, error);
}
lie_status lie_qwen_session_configure_vision(lie_qwen_session_host *host,
    const lie_qwen_session_control_operations *ops, void *reset_context,
    const uint8_t *incoming, size_t incoming_bytes,
    const uint8_t *current, size_t current_bytes,
    lie_status (*attach)(void *, lie_error *), void *attach_context, lie_error *error) {
    if (!host || !reset_operations(ops) || !attach ||
        (incoming_bytes && !incoming) || (current_bytes && !current))
        return fail(error, "Invalid Qwen vision session binding");
    const bool same = incoming_bytes == current_bytes &&
        (!incoming_bytes || memcmp(incoming, current, incoming_bytes) == 0);
    if (host->tokens.count && !same) {
        lie_status status = lie_qwen_session_reset(host, ops, reset_context, error);
        if (status != LIE_OK) return status;
    }
    const bool was_valid = host->valid;
    host->valid = false;
    lie_status status = attach(attach_context, error);
    if (status == LIE_OK) host->valid = was_valid;
    return status;
}
bool lie_qwen_batch_admit(const lie_qwen_batch_peer *peers, size_t count,
    size_t index, lie_qwen_batch_kind kind, const void *accepted_model) {
    if(!peers || !count || count>8 || index>=count ||
       (kind!=LIE_QWEN_BATCH_DECODE && kind!=LIE_QWEN_BATCH_EVALUATE))
        return false;
    const lie_qwen_batch_peer *peer=&peers[index];
    if(!peer->session || !peer->model || !peer->host_valid ||
       !peer->token_eligible || (accepted_model && peer->model!=accepted_model))
        return false;
    if(kind==LIE_QWEN_BATCH_DECODE && (!peer->sampler || !peer->result))
        return false;
    for(size_t j=0;j<count;++j) {
        if(j==index)continue;
        if(peer->session==peers[j].session)return false;
        if(kind==LIE_QWEN_BATCH_DECODE &&
           (peer->sampler==peers[j].sampler || peer->result==peers[j].result))
            return false;
    }
    return true;
}
bool lie_qwen_batch_collect(lie_qwen_batch_peer *peers, size_t count,
    lie_qwen_batch_kind kind, const lie_qwen_batch_collect_operations *ops,
    void *context, size_t *selected) {
    if (!peers || !count || count > 8 ||
        (kind != LIE_QWEN_BATCH_DECODE && kind != LIE_QWEN_BATCH_EVALUATE) ||
        !ops || !ops->read || !ops->reject || !ops->check_cancellation ||
        !ops->accept || !selected) return false;
    const void *model = NULL;
    *selected = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!ops->read(context, i, &peers[i])) return false;
        if (!lie_qwen_batch_admit(peers, count, i, kind, model)) {
            if (!ops->reject(context, i)) return false;
            continue;
        }
        bool accepted = false;
        if (!ops->check_cancellation(context, i, &accepted)) return false;
        if (!accepted) continue;
        model = peers[i].model;
        if (!ops->accept(context, i)) return false;
        ++*selected;
    }
    return true;
}
bool lie_qwen_batch_forward_plan(const lie_qwen_batch_forward_row *rows,
    size_t count, lie_qwen_batch_forward_position *positions,
    uint32_t *total_rows, size_t *included_count) {
    if (!rows || !positions || !total_rows || !included_count ||
        !count || count > 8) return false;
    uint32_t offset = 0;
    size_t selected = 0;
    for (size_t i = 0; i < count; ++i) {
        const bool included = rows[i].ready && rows[i].tokens != 0;
        if (included && rows[i].tokens > UINT32_MAX - offset) return false;
        positions[i] = (lie_qwen_batch_forward_position){included, offset};
        if (included) {
            offset += (uint32_t)rows[i].tokens;
            ++selected;
        }
    }
    *total_rows = offset;
    *included_count = selected;
    return true;
}
bool lie_qwen_batch_complete(lie_qwen_batch_kind kind,
    const lie_qwen_batch_completion_row *rows, size_t count,
    const lie_qwen_batch_completion_operations *ops, void *context) {
    if ((kind != LIE_QWEN_BATCH_DECODE && kind != LIE_QWEN_BATCH_EVALUATE) ||
        !rows || !count || count > 8 || !ops || !ops->has_error ||
        !ops->cancelled || !ops->mark_cancelled || !ops->select_logits ||
        !ops->finish || !ops->publish) return false;
    for (size_t i = 0; i < count; ++i) {
        bool value = false;
        if (!ops->has_error(context, i, &value)) return false;
        if (value) continue;
        if (!ops->cancelled(context, i, &value)) return false;
        if (value) {
            if (!ops->mark_cancelled(context, i)) return false;
            continue;
        }
        if (kind == LIE_QWEN_BATCH_DECODE && !rows[i].tokens) {
            if (!ops->publish(context, i, true)) return false;
            continue;
        }
        if (!ops->select_logits(context, i, rows[i].offset, &value))
            return false;
        if (!value) continue;
        if (!ops->finish(context, i, &value)) return false;
        if (!ops->publish(context, i, value)) return false;
    }
    return true;
}
lie_qwen_batch_finish lie_qwen_batch_finish_peer(bool completed,
    bool has_error, bool cancelled, bool same_mutation_epoch) {
    if(completed)return LIE_QWEN_BATCH_DONE;
    if(has_error)return LIE_QWEN_BATCH_FAILED;
    if(cancelled)return LIE_QWEN_BATCH_CANCEL;
    return same_mutation_epoch?LIE_QWEN_BATCH_RETRY:LIE_QWEN_BATCH_FAILED;
}
bool lie_qwen_batch_invalidate_failed(bool completed, bool same_mutation_epoch) {
    return !completed && !same_mutation_epoch;
}
bool lie_qwen_batch_finalize(size_t count,
    const lie_qwen_batch_final_operations *ops, void *context,
    bool *all_completed) {
    if (!count || count > 8 || !ops || !ops->read || !ops->retry ||
        !ops->set_error || !ops->publish || !all_completed) return false;
    bool success = true;
    for (size_t i = 0; i < count; ++i) {
        lie_qwen_batch_state state = {0};
        if (!ops->read(context, i, &state)) return false;
        if (!state.completed && !state.has_error) {
            const lie_qwen_batch_finish finish = lie_qwen_batch_finish_peer(
                false, false, state.cancelled, state.same_mutation_epoch);
            if (finish == LIE_QWEN_BATCH_RETRY) {
                /* An untouched peer may retry from its original host frontier. */
                if (!state.host) return false;
                state.host->valid = true;
                if (!ops->retry(context, i) ||
                    !ops->read(context, i, &state)) return false;
            } else {
                const lie_qwen_batch_error_kind error =
                    finish == LIE_QWEN_BATCH_CANCEL
                        ? LIE_QWEN_BATCH_ERROR_CANCELLED
                        : LIE_QWEN_BATCH_ERROR_EXECUTION;
                if (!ops->set_error(context, i, error)) return false;
                state.has_error = true;
            }
        }
        if (!state.completed) {
            if (!state.has_error &&
                !ops->set_error(context, i, LIE_QWEN_BATCH_ERROR_REQUEST))
                return false;
            if (state.host && lie_qwen_batch_invalidate_failed(
                    false, state.same_mutation_epoch)) state.host->valid = false;
            success = false;
        } else {
            if (!state.host) return false;
            state.host->valid = true;
        }
        if (!ops->publish(context, i, state.completed)) return false;
    }
    *all_completed = success;
    return true;
}
bool lie_qwen_mtp_run_rounds(size_t rows,
    const lie_qwen_mtp_round_operations *ops, void *context) {
    if (!rows || rows > 8 || !ops || !ops->ready || !ops->heads ||
        !ops->append || !ops->bodies) return false;
    for (;;) {
        size_t heads[8], bodies[8], head_count = 0, body_count = 0;
        for (size_t i = 0; i < rows; ++i) {
            bool ready = false;
            if (!ops->ready(context, i, &ready)) return false;
            if (ready) heads[head_count++] = i;
        }
        if (!head_count) return true;
        if (!ops->heads(context, heads, head_count)) return false;
        for (size_t i = 0; i < rows; ++i) {
            bool ready = false, needs_body = false;
            if (!ops->ready(context, i, &ready)) return false;
            if (!ready) continue;
            if (!ops->append(context, i, &needs_body)) return false;
            if (needs_body) bodies[body_count++] = i;
        }
        if (body_count && !ops->bodies(context, bodies, body_count))
            return false;
    }
}
