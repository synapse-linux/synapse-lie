/* SPDX-License-Identifier: MIT */
#include "lie/qwen_session_control.h"
#include "lie/qwen_pending_values.h"
#include <assert.h>
#include <math.h>
#include <string.h>

typedef struct {
    unsigned events[3], count, fail_at;
    bool has_work;
} fixture;
static lie_status record(fixture *f, unsigned event) {
    assert(f->count < 3);
    f->events[f->count++] = event;
    return f->fail_at == event ? LIE_BACKEND_FAILED : LIE_OK;
}
static lie_status prepare(void *context, bool *has_work, lie_error *error) {
    (void)error;
    fixture *f = context;
    *has_work = f->has_work;
    return record(f, 1);
}
static lie_status forward(void *context, lie_error *error) {
    (void)error;
    return record(context, 2);
}
static lie_status finish(void *context, lie_error *error) {
    (void)error;
    return record(context, 3);
}
typedef struct {
    lie_qwen_session_host *host;
    unsigned events[6], count, fail_at;
    int32_t result[4], correction;
    size_t result_count;
} commit_fixture;
static lie_status commit_leaf(void *context, lie_qwen_decode_commit_action action,
    const int32_t *values, size_t count, lie_error *error) {
    (void)error;
    commit_fixture *f = context;
    assert(f->count < 6);
    f->events[f->count++] = (unsigned)action;
    assert(f->host->tokens.count >= count);
    if (f->fail_at == (unsigned)action) return LIE_BACKEND_FAILED;
    if (action == LIE_QWEN_DECODE_RESULT) {
        assert(count <= 4);
        memcpy(f->result, values, count * sizeof(*values));
        f->result_count = count;
    }
    if (action == LIE_QWEN_DECODE_DEFER) {
        assert(count == 1);
        f->correction = *values;
    }
    if (action == LIE_QWEN_DECODE_RESULT_APPEND) {
        assert(count == 1 && f->result_count < 4);
        f->result[f->result_count++] = *values;
    }
    return LIE_OK;
}
static void commit_cases(void) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    lie_qwen_mtp_length length;
    lie_qwen_mtp_length_init(&length, 7, 1);
    const int32_t prompt = 5;
    assert(lie_session_buffer_append(&host.tokens, &prompt, 1) == LIE_OK);
    const int32_t ordinary[] = {11};
    const lie_qwen_decode_commit_plan one = {.chain=ordinary, .chain_count=1,
        .keep=1, .base=1};
    commit_fixture f = {.host = &host};
    assert(lie_qwen_decode_commit(&host, &length, &one, commit_leaf,
        &f, NULL) == LIE_OK);
    assert(host.tokens.count == 2 && ((int32_t *)host.tokens.data)[1] == 11);
    assert(host.hidden_base == 1 && f.result_count == 1 && f.result[0] == 11);
    assert(f.count == 2 && f.events[0] == LIE_QWEN_DECODE_ACCEPT &&
        f.events[1] == LIE_QWEN_DECODE_RESULT);
    assert(host.statistics.cycles == 0 && length.state.retry_tokens == 0);
    const int32_t speculative[] = {12, 13, 14};
    const lie_qwen_decode_commit_plan many = {.chain=speculative, .chain_count=3,
        .keep=2, .base=2, .speculative=true, .has_correction=true, .correction=99};
    memset(&f, 0, sizeof(f));
    f.host = &host;
    assert(lie_qwen_decode_commit(&host, &length, &many, commit_leaf,
        &f, NULL) == LIE_OK);
    assert(host.tokens.count == 4 && ((int32_t *)host.tokens.data)[2] == 12 &&
        ((int32_t *)host.tokens.data)[3] == 13);
    assert(host.hidden_base == 2 && host.statistics.cycles == 1 &&
        host.statistics.drafted == 2 && host.statistics.accepted == 1);
    assert(f.result_count == 2 && f.result[0] == 12 && f.result[1] == 13);
    assert(f.count == 3 && f.events[0] == LIE_QWEN_DECODE_RESULT &&
        f.events[1] == LIE_QWEN_DECODE_REWIND &&
        f.events[2] == LIE_QWEN_DECODE_DEFER && f.correction == 99);
    const int32_t stopped[] = {15, 16};
    const lie_qwen_decode_commit_plan stop = {.chain=stopped, .chain_count=2,
        .keep=1, .base=4, .speculative=true, .stop=true};
    memset(&f, 0, sizeof(f));
    f.host = &host;
    assert(lie_qwen_decode_commit(&host, &length, &stop, commit_leaf,
        &f, NULL) == LIE_OK);
    assert(host.statistics.cycles == 2 && host.statistics.drafted == 3 &&
        host.statistics.accepted == 1 && f.count == 2 &&
        f.events[1] == LIE_QWEN_DECODE_REWIND);
    const lie_qwen_decode_commit_plan invalid = {.chain=stopped, .chain_count=2,
        .keep=3, .base=5, .speculative=true};
    lie_error error = {0};
    assert(lie_qwen_decode_commit(&host, &length, &invalid, commit_leaf,
        &f, &error) == LIE_INVALID);
    assert(!strcmp(error.message, "Invalid Qwen decode commit binding"));
    assert(host.tokens.count == 5);
    const lie_qwen_decode_commit_plan failed = {.chain=ordinary, .chain_count=1,
        .keep=1, .base=5};
    memset(&f, 0, sizeof(f));
    f.host = &host;
    f.fail_at = LIE_QWEN_DECODE_ACCEPT;
    assert(lie_qwen_decode_commit(&host, &length, &failed, commit_leaf,
        &f, NULL) == LIE_BACKEND_FAILED);
    assert(host.tokens.count == 6 && host.hidden_base == 5 &&
        f.count == 1 && f.result_count == 0 &&
        host.statistics.cycles == 2);
    const lie_qwen_decode_commit_plan speculative_failure = {.chain=stopped,
        .chain_count=2, .keep=1, .base=6, .speculative=true};
    memset(&f, 0, sizeof(f));
    f.host = &host;
    f.fail_at = LIE_QWEN_DECODE_RESULT;
    assert(lie_qwen_decode_commit(&host, &length, &speculative_failure,
        commit_leaf, &f, NULL) == LIE_BACKEND_FAILED);
    assert(host.tokens.count == 7 && host.hidden_base == 6 &&
        f.count == 1 && f.events[0] == LIE_QWEN_DECODE_RESULT &&
        host.statistics.cycles == 2 && f.result_count == 0);
    lie_qwen_session_host_release(&host);
}
static void draft_replay_cases(void) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    const int32_t history[] = {3, 5, 7, 11};
    assert(lie_session_buffer_append(&host.tokens, history, 4) == LIE_OK);
    host.hidden_base = 1;
    lie_session_buffer replay = {.type = LIE_SESSION_STORAGE_I32};
    int32_t hidden_row = -1;
    lie_error error = {0};
    assert(lie_qwen_draft_replay(&host, 1, 13, &replay, &hidden_row,
        &error) == LIE_OK);
    assert(replay.count == 3 && hidden_row == 0);
    const int32_t *values = replay.data;
    assert(values[0] == 7 && values[1] == 11 && values[2] == 13);
    assert(lie_qwen_draft_replay(&host, 3, 17, &replay, &hidden_row,
        &error) == LIE_OK);
    assert(replay.count == 1 && ((int32_t *)replay.data)[0] == 17 &&
        hidden_row == 2);
    assert(lie_qwen_draft_replay(&host, 4, 19, &replay, &hidden_row,
        &error) == LIE_OK);
    assert(replay.count == 1 && hidden_row == 2);
    assert(lie_qwen_draft_replay(&host, 0, 19, &replay, &hidden_row,
        &error) == LIE_INVALID);
    assert(!strcmp(error.message,
        "draft block fell behind the kept hidden rows"));
    assert(replay.count == 1 && hidden_row == 2);
    lie_session_buffer_release(&replay);
    lie_qwen_session_host_release(&host);
}
static void pending_chain_cases(void) {
    lie_session_buffer chain = {.type = LIE_SESSION_STORAGE_I32};
    lie_error error = {0};
    assert(lie_qwen_pending_chain_append(&chain, 7, &error) == LIE_INVALID);
    assert(!strcmp(error.message, "Invalid Qwen pending chain binding"));
    assert(lie_qwen_pending_chain_begin(&chain, 5, &error) == LIE_OK);
    assert(lie_qwen_pending_chain_append(&chain, 7, &error) == LIE_OK);
    assert(lie_qwen_pending_chain_append(&chain, 11, &error) == LIE_OK);
    assert(chain.count == 3);
    const int32_t *values = chain.data;
    assert(values[0] == 5 && values[1] == 7 && values[2] == 11);
    assert(lie_qwen_pending_chain_begin(&chain, 13, &error) == LIE_OK);
    assert(chain.count == 1 && ((int32_t *)chain.data)[0] == 13);
    lie_session_buffer_release(&chain);
}
static void pending_state_cases(void) {
    lie_qwen_pending_decode_state pending = {0};
    lie_qwen_pending_begin_plain(&pending, 9);
    assert(pending.base == 9 && !pending.speculative &&
        !lie_qwen_pending_more(&pending, 0));
    lie_qwen_pending_capture_rng(&pending, UINT64_C(0x12345678));
    assert(pending.draft_rng == UINT64_C(0x12345678));
    lie_qwen_pending_begin_speculative(&pending, 12, 4, 17, true, false);
    assert(pending.base == 12 && pending.width == 4 &&
        pending.speculative && pending.sampled &&
        !pending.gpu_greedy && !pending.gpu_verification &&
        pending.draft == 17 &&
        pending.draft_rng == UINT64_C(0x12345678));
    assert(lie_qwen_pending_more(&pending, 1));
    assert(!lie_qwen_pending_more(&pending, 4));
    lie_qwen_pending_set_draft(&pending, 19);
    assert(pending.draft == 19);
    lie_qwen_pending_decode_state greedy = {0};
    lie_qwen_pending_begin_speculative(&greedy, 0, 2, 3, false, true);
    assert(greedy.gpu_greedy && greedy.gpu_verification &&
        !greedy.sampled && greedy.draft_rng == 0);
}
static void pending_proposal_storage_cases(void) {
    typedef struct {
        uint32_t ids[64];
        float masses[64];
        size_t count;
        uint32_t selected;
        float probability;
    } proposal;
    lie_qwen_pending_values values = {0};
    proposal first = {.count = 1, .selected = 17, .probability = 1};
    first.ids[0] = 17;
    first.masses[0] = 1;
    assert(lie_qwen_pending_values_append(&values, &first, sizeof(first)) == LIE_OK);
    assert(values.count == 1 && values.capacity == 1);
    /* Growth must preserve a source borrowed from the previous allocation. */
    const void *borrowed = lie_qwen_pending_values_at(&values, 0);
    assert(lie_qwen_pending_values_append(&values, borrowed,
        sizeof(first)) == LIE_OK);
    assert(values.count == 2 && values.capacity == 2);
    const proposal *second = lie_qwen_pending_values_at(&values, 1);
    assert(second && second->selected == 17 && second->ids[0] == 17 &&
        second->masses[0] == 1);
    assert(lie_qwen_pending_values_at(&values, 2) == NULL);
    assert(lie_qwen_pending_values_append(&values, &first,
        sizeof(first) - 1) == LIE_INVALID);
    assert(values.count == 2 && values.capacity == 2);
    for (size_t i = 0; i < 3; ++i)
        assert(lie_qwen_pending_values_append(&values, &first,
            sizeof(first)) == LIE_OK);
    assert(values.count == 5 && values.capacity == 8);
    lie_qwen_pending_values_release(&values);
    assert(!values.data && !values.count && !values.capacity &&
        !values.element_size);
}
static void batch_evaluate_publish_cases(void) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    const int32_t prompt[] = {3, 5, 7};
    assert(lie_session_buffer_append(&host.tokens, prompt, 3) == LIE_OK);
    host.hidden_base = 1;
    assert(lie_qwen_batch_evaluate_publish(&host, 11, NULL) == LIE_OK);
    assert(host.hidden_base == 3 && host.tokens.count == 4 &&
        ((int32_t *)host.tokens.data)[3] == 11);
    assert(lie_qwen_batch_evaluate_publish(&host, 13, NULL) == LIE_OK);
    assert(host.hidden_base == 4 && host.tokens.count == 5 &&
        ((int32_t *)host.tokens.data)[4] == 13);
    lie_error error = {0};
    assert(lie_qwen_batch_evaluate_publish(NULL, 17, &error) == LIE_INVALID);
    assert(!strcmp(error.message, "Invalid Qwen batch evaluate binding"));
    lie_qwen_session_host_release(&host);
}
static void snapshot_restore_commit_cases(void) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    const int32_t prior[] = {2};
    assert(lie_session_buffer_append(&host.tokens, prior, 1) == LIE_OK);
    host.hidden_base = 1;
    host.draft_token = 17;
    host.statistics.cycles = 3;
    host.valid = false;
    lie_qwen_mtp_length policy, restored;
    lie_qwen_mtp_length_init(&policy, 7, 1);
    lie_qwen_mtp_length_init(&restored, 7, 1);
    restored.state.retry_tokens = 4;
    lie_session_buffer tokens = {.type = LIE_SESSION_STORAGE_I32};
    lie_session_buffer logits = {.type = LIE_SESSION_STORAGE_F32};
    const int32_t history[] = {3, 5, 7};
    const float scores[] = {0.5f, -1.0f};
    assert(lie_session_buffer_append(&tokens, history, 3) == LIE_OK);
    assert(lie_session_buffer_append(&logits, scores, 2) == LIE_OK);
    lie_error error = {0};
    assert(lie_qwen_snapshot_restore_commit(&host, &policy, &restored,
        &tokens, &logits, 2, 1, &error) == LIE_INVALID);
    assert(!strcmp(error.message, "Invalid Qwen snapshot restore binding"));
    assert(host.tokens.count == 1 && tokens.count == 3 && !host.valid);
    assert(lie_qwen_snapshot_restore_commit(&host, &policy, &restored,
        &tokens, &logits, 3, 1, &error) == LIE_OK);
    assert(host.valid && host.hidden_base == 2 && host.draft_token == 0 &&
        host.statistics.cycles == 0 && policy.state.retry_tokens == 4);
    assert(host.tokens.count == 3 && host.logits.count == 2 &&
        tokens.count == 0 && logits.count == 0);
    assert(((int32_t *)host.tokens.data)[2] == 7 &&
        ((float *)host.logits.data)[1] == -1.0f);
    lie_session_buffer_release(&tokens);
    lie_session_buffer_release(&logits);
    lie_qwen_session_host_release(&host);
}
typedef struct {
    lie_qwen_decode_prepare_action events[16];
    size_t count;
    lie_qwen_decode_prepare_action fail_at;
    size_t speculative_limit;
    bool stop;
} prepare_fixture;
static lie_status prepare_leaf(void *context,
    lie_qwen_decode_prepare_action action, lie_qwen_decode_prepare_state *state,
    lie_error *error) {
    (void)error;
    prepare_fixture *f = context;
    assert(f->count < 16);
    f->events[f->count++] = action;
    if (action == LIE_QWEN_PREPARE_FACTS) {
        state->context_tokens = 64;
        state->max_speculative = f->speculative_limit;
    }
    if (action == LIE_QWEN_PREPARE_CHECK_STOP) state->stop = f->stop;
    if (action == LIE_QWEN_PREPARE_SAMPLE_MODE) state->sampled = true;
    return action == f->fail_at ? LIE_BACKEND_FAILED : LIE_OK;
}
static void transition_case(size_t keep) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    const int32_t prompt = 7, chain[] = {11, 13}, anchor = 17;
    assert(lie_session_buffer_append(&host.tokens, &prompt, 1) == LIE_OK);
    lie_qwen_mtp_length length;
    lie_qwen_mtp_length_init(&length, 2, 8);
    lie_qwen_mtp_length_set_ds4_cycle(&length, true);
    lie_qwen_mtp_length_set_ds4_pending(&length, 1, prompt);
    lie_qwen_mtp_length_set_ds4_cycle(&length, false);
    lie_qwen_mtp_length_set_exact_serial(&length, true);
    const lie_qwen_decode_commit_plan plan = {.chain=chain, .chain_count=2,
        .keep=keep, .base=1, .speculative=true};
    commit_fixture commit = {.host=&host};
    assert(lie_qwen_decode_commit(&host, &length, &plan, commit_leaf, &commit, NULL) == LIE_OK);
    assert(commit.events[commit.count-1] == LIE_QWEN_DECODE_REWIND);
    const uint32_t base = host.hidden_base;
    const size_t count = host.tokens.count;
    assert(base == plan.base && count == base + keep);
    lie_qwen_mtp_length control = length;
    lie_qwen_mtp_length_set_ds4_cycle(&control, true);
    assert(lie_qwen_mtp_length_choose(&control, 2, (uint32_t)count) == 0);
    lie_qwen_mtp_length_enter_from_batch(&length, base, count, base);
    lie_qwen_mtp_length_set_exact_serial(&length, false);
    assert(length.ds4_seeded && !length.ds4_pending_valid && !length.ds4_cycles);
    assert(!memcmp(&length.state, &control.state, sizeof(length.state)));
    lie_qwen_decode_prepare_state state = {
        .max_tokens=3, .history_tokens=count, .has_result=true, .mtp_enabled=true
    };
    prepare_fixture f = {.speculative_limit=3};
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 2 && f.count == 7 &&
        f.events[4] == LIE_QWEN_PREPARE_CATCH_UP &&
        f.events[6] == LIE_QWEN_PREPARE_APPEND_DRAFT);
    lie_session_buffer replay = {.type=LIE_SESSION_STORAGE_I32};
    int32_t row = -1;
    assert(lie_qwen_draft_replay(&host, base, anchor, &replay, &row, NULL) == LIE_OK);
    const int32_t *tokens = replay.data;
    assert(row == 0 && replay.count == keep && tokens[keep-1] == anchor);
    if (keep == 2) assert(tokens[0] == chain[1]);
    lie_session_buffer_release(&replay);
    f = (prepare_fixture){.speculative_limit=3};
    state.max_tokens = 1;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 1 && f.count == 4);
    lie_qwen_session_host_release(&host);
}
static void prepare_cases(void) {
    lie_qwen_mtp_length length;
    lie_qwen_mtp_length_init(&length, 7, 1);
    lie_qwen_decode_prepare_state state = {
        .max_tokens = 4, .history_tokens = 8, .has_result = true,
        .stop_at_eos = true, .mtp_enabled = true
    };
    prepare_fixture f = {.speculative_limit = 4};
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width >= 2 && state.width <= 4 && state.base == 8);
    assert(f.count >= 7 && f.events[0] == LIE_QWEN_PREPARE_RESET_RESULT &&
        f.events[1] == LIE_QWEN_PREPARE_FACTS &&
        f.events[2] == LIE_QWEN_PREPARE_DRAW_ANCHOR &&
        f.events[3] == LIE_QWEN_PREPARE_CHECK_STOP &&
        f.events[4] == LIE_QWEN_PREPARE_SAMPLE_MODE &&
        f.events[5] == LIE_QWEN_PREPARE_CATCH_UP &&
        f.events[6] == LIE_QWEN_PREPARE_INIT_PENDING);
    size_t appended = 0, forwarded = 0;
    for (size_t i = 7; i < f.count; ++i) {
        if (f.events[i] == LIE_QWEN_PREPARE_APPEND_DRAFT) ++appended;
        if (f.events[i] == LIE_QWEN_PREPARE_MTP_FORWARD) ++forwarded;
    }
    assert(appended == state.width - 1 && forwarded == state.width - 2);
    f = (prepare_fixture){.speculative_limit = 4, .stop = true};
    state.stop = false;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(f.count == 5 && f.events[4] == LIE_QWEN_PREPARE_MARK_STOP);
    f = (prepare_fixture){.speculative_limit = 4};
    state.stop = false;
    state.defer_head = true;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(f.count == 6 && f.events[5] == LIE_QWEN_PREPARE_INIT_PENDING);
    f = (prepare_fixture){.speculative_limit = 1};
    state.defer_head = false;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 1 && f.count == 6 &&
        f.events[4] == LIE_QWEN_PREPARE_CATCH_UP &&
        f.events[5] == LIE_QWEN_PREPARE_INIT_PENDING);
    f = (prepare_fixture){.speculative_limit = 4};
    state.mtp_enabled = false;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 4 && f.count == 5 &&
        f.events[4] == LIE_QWEN_PREPARE_INIT_PENDING);
    f = (prepare_fixture){.speculative_limit = 4};
    state.mtp_enabled = true;
    state.history_tokens = 64;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 0 && f.count == 3 &&
        f.events[2] == LIE_QWEN_PREPARE_MARK_STOP);
    state.history_tokens = 8;
    f = (prepare_fixture){.speculative_limit = 4,
        .fail_at = LIE_QWEN_PREPARE_MTP_FORWARD};
    state.has_batch_drafts = true;
    state.batch_drafts = 3;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, NULL) ==
        LIE_BACKEND_FAILED);
    assert(f.events[f.count - 1] == LIE_QWEN_PREPARE_MTP_FORWARD);
    lie_qwen_mtp_length ds4;
    lie_qwen_mtp_length_init(&ds4, 2, 1);
    lie_qwen_mtp_length_set_ds4_cycle(&ds4, true);
    state.has_batch_drafts = false;
    state.max_tokens = 3;
    state.stop = false;
    f = (prepare_fixture){.speculative_limit = 3};
    assert(lie_qwen_decode_prepare(&ds4, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 1 && f.count == 5 &&
        f.events[4] == LIE_QWEN_PREPARE_INIT_PENDING);
    /* A fixed vector group can propose on this same unseeded frontier.
     * Compare independent owner copies before either publishes a token. */
    lie_qwen_mtp_length grouped = ds4;
    lie_qwen_mtp_length_set_ds4_cycle(&grouped, false);
    lie_qwen_decode_prepare_state row = state;
    row.has_batch_drafts = row.defer_head = true;
    row.batch_drafts = 1;
    prepare_fixture vector = {.speculative_limit = 2};
    assert(lie_qwen_decode_prepare(&grouped, &row, prepare_leaf, &vector, NULL) == LIE_OK);
    assert(row.base == state.base && row.width == 2);
    assert(vector.events[vector.count - 1] == LIE_QWEN_PREPARE_INIT_PENDING);
    row.max_tokens = 1;
    vector.count = 0;
    assert(lie_qwen_decode_prepare(&grouped, &row, prepare_leaf, &vector, NULL) == LIE_OK);
    assert(row.width == 1 && row.base == state.base);
    lie_qwen_mtp_length_observe_ar_token(&ds4);
    f = (prepare_fixture){.speculative_limit = 3};
    assert(lie_qwen_decode_prepare(&ds4, &state, prepare_leaf, &f, NULL) == LIE_OK);
    assert(state.width == 2 && f.count == 8 &&
        f.events[5] == LIE_QWEN_PREPARE_CATCH_UP &&
        f.events[7] == LIE_QWEN_PREPARE_APPEND_DRAFT);
    lie_error error = {0};
    state.has_result = false;
    f.count = 0;
    assert(lie_qwen_decode_prepare(&length, &state, prepare_leaf, &f, &error) ==
        LIE_INVALID);
    assert(f.count == 0 && !strcmp(error.message,
        "decode needs an output, a positive budget and a synced prompt"));
}
typedef struct {
    lie_qwen_decode_verify_action events[12];
    size_t count;
    lie_qwen_decode_verify_action fail_at;
    int32_t token;
    float value;
    bool accepted, stop, match_chain;
    lie_qwen_decode_verify_decision decision;
} verify_fixture;
static lie_status verify_leaf(void *context, lie_qwen_decode_verify_action action,
    lie_qwen_decode_verify_state *state, lie_error *error) {
    (void)error;
    verify_fixture *f = context;
    assert(f->count < 12);
    f->events[f->count++] = action;
    if (action == f->fail_at) return LIE_BACKEND_FAILED;
    if (action == LIE_QWEN_VERIFY_GREEDY_ITEM ||
        action == LIE_QWEN_VERIFY_SAMPLED_ITEM) {
        state->token = f->match_chain ? state->chain[state->keep] : f->token;
        state->value = f->value;
        state->accepted = f->accepted;
    }
    if (action == LIE_QWEN_VERIFY_CHECK_STOP) state->stop = f->stop;
    if (action == LIE_QWEN_VERIFY_DETERMINISTIC_ITEM)
        state->decision = f->decision;
    return LIE_OK;
}
static void verify_cases(void) {
    const int32_t chain[] = {10, 20, 30};
    lie_qwen_decode_verify_state state = {
        .chain = chain, .chain_count = 3, .gpu_greedy = true
    };
    verify_fixture f = {.value = 1.0f, .match_chain = true};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 3 && !state.stop && !state.has_correction);
    assert(f.count == 8 && f.events[0] == LIE_QWEN_VERIFY_ACCEPT_ANCHOR &&
        f.events[1] == LIE_QWEN_VERIFY_GREEDY_BATCH &&
        f.events[4] == LIE_QWEN_VERIFY_ACCEPT_TOKEN);
    f = (verify_fixture){.token = 25, .value = 1.0f};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && f.count == 4);
    f = (verify_fixture){.token = 20, .value = 1.0f, .stop = true};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && state.stop && f.count == 4);
    f = (verify_fixture){.token = 20, .value = NAN};
    lie_error error = {0};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, &error) == LIE_INVALID);
    assert(f.count == 3 && !strcmp(error.message,
        "logit distribution contains no finite values"));
    state.gpu_greedy = false;
    state.sampled = true;
    f = (verify_fixture){.token = 42, .accepted = false};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && state.has_correction && state.correction == 42 &&
        f.count == 3);
    f = (verify_fixture){.token = 20, .accepted = true, .stop = true};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && state.stop && !state.has_correction);
    state.sampled = false;
    f = (verify_fixture){.decision = LIE_QWEN_VERIFY_REJECT};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && !state.stop && f.count == 2);
    f = (verify_fixture){.decision = LIE_QWEN_VERIFY_STOP};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 1 && state.stop);
    f = (verify_fixture){.decision = LIE_QWEN_VERIFY_ACCEPT};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) == LIE_OK);
    assert(state.keep == 3 && f.count == 3);
    f = (verify_fixture){.fail_at = LIE_QWEN_VERIFY_DETERMINISTIC_ITEM};
    assert(lie_qwen_decode_verify(&state, verify_leaf, &f, NULL) ==
        LIE_BACKEND_FAILED);
    assert(state.keep == 1 && f.count == 2);
}
typedef struct {
    lie_qwen_decode_finish_action events[4];
    size_t count;
    lie_qwen_decode_finish_action fail_at;
    bool stop;
} finish_fixture;
static lie_status finish_leaf(void *context,
    lie_qwen_decode_finish_action action,
    const lie_qwen_decode_finish_state *state, lie_error *error) {
    (void)error;
    finish_fixture *f = context;
    assert(f->count < 4);
    f->events[f->count++] = action;
    if (action == LIE_QWEN_FINISH_SET_STOP) f->stop = state->stop;
    return action == f->fail_at ? LIE_BACKEND_FAILED : LIE_OK;
}
static void greedy_filter_cases(void) {
    const uint32_t cut = UINT32_C(0x3f19999a);
    lie_qwen_pending_decode_state original = {0};
    lie_qwen_pending_begin_speculative(&original, 1, 2, 20, false, false);
    const uint32_t invalid[] = {0, 0x3f800001, 0x7f800000, 0x7fc00000, 0xffffffff};
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
        lie_qwen_pending_decode_state p = original;
        assert(!lie_qwen_pending_filter_greedy(&p, 1, invalid[i]));
        assert(p.speculative && p.width == 2 && p.draft == 20);
    }
    assert(!lie_qwen_pending_filter_greedy(NULL, 1, cut));
    assert(!lie_qwen_pending_filter_greedy(&original, 2, cut));
    for (int i = 0; i < 6; ++i) {
        lie_qwen_pending_decode_state p = original;
        if (i == 0) p.sampled = true;
        if (i == 1) p.gpu_greedy = true;
        if (i == 2) p.gpu_verification = true;
        if (i == 3) p.width = 3;
        if (i == 4) p.speculative = false;
        if (i == 5) p.draft = -1;
        assert(!lie_qwen_pending_filter_greedy(&p, 1, cut - 1));
    }
    /* Every one/two-position layout, including cancellation in the middle. */
    for (unsigned mask = 0; mask < 256; ++mask) {
        lie_qwen_batch_forward_row rows[8];
        lie_qwen_batch_forward_position offsets[8];
        for (size_t i = 0; i < 8; ++i) {
            lie_qwen_pending_decode_state p = original;
            bool keep = (mask & (1u << i)) != 0;
            assert(lie_qwen_pending_filter_greedy(&p, 1, keep ? cut : cut - 1));
            assert(lie_qwen_pending_more(&p, 1) == keep && p.base == 1);
            assert(p.width == 1u + keep && p.speculative == keep);
            assert(!lie_qwen_pending_more(&p, p.width));
            rows[i] = (lie_qwen_batch_forward_row){true, p.width};
        }
        for (unsigned cancelled = 0; cancelled < 2; ++cancelled) {
            rows[3].ready = !cancelled;
            uint32_t total = 0, expected = 0;
            size_t included = 0;
            assert(lie_qwen_batch_forward_plan(rows, 8, offsets, &total, &included));
            for (size_t i = 0; i < 8; ++i) {
                assert(offsets[i].offset == expected && offsets[i].included == rows[i].ready);
                if (rows[i].ready) expected += (uint32_t)rows[i].tokens;
            }
            assert(included == 8u-cancelled && total == expected);
        }
    }
    /* Keep, drop, reject, drop, keep on a single continuing history. */
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    lie_qwen_mtp_length length;
    lie_qwen_mtp_length_init(&length, 7, 1);
    const int32_t prompt = 5;
    assert(lie_session_buffer_append(&host.tokens, &prompt, 1) == LIE_OK);
    lie_session_buffer scratch = {.type = LIE_SESSION_STORAGE_I32};
    for (int i = 0; i < 5; ++i) {
        const uint32_t base = (uint32_t)host.tokens.count;
        lie_qwen_pending_decode_state p = original;
        p.base = base;
        bool drop = i % 2 != 0;
        assert(lie_qwen_pending_filter_greedy(&p, 1, drop ? cut-1 : cut+1));
        const int32_t chain[] = {10+i, 20};
        lie_qwen_decode_finish_state state = {
            .chain=chain, .chain_count=p.width, .base=p.base, .speculative=p.speculative};
        verify_fixture v = {.decision=i == 2 ? LIE_QWEN_VERIFY_REJECT : LIE_QWEN_VERIFY_ACCEPT};
        finish_fixture f = {0};
        commit_fixture c = {.host=&host};
        assert(lie_qwen_decode_finish(&host, &length, &state, verify_leaf, &v,
            finish_leaf, &f, commit_leaf, &c, NULL) == LIE_OK);
        const size_t kept = drop || i == 2 ? 1 : 2;
        assert(state.keep == kept && !state.correction_replayed && c.result_count == kept);
        assert(f.count == (drop ? 0u : 3u));
        if (drop) assert(v.count == 0);
        else assert(f.events[1] == LIE_QWEN_FINISH_ROLLBACK);
        assert(host.tokens.count == base + kept && host.hidden_base == base);
        assert(!memcmp((int32_t *)host.tokens.data + base, chain, kept*sizeof(*chain)));
        int32_t row = -1;
        assert(lie_qwen_draft_replay(&host, base, 11+i, &scratch, &row, NULL) == LIE_OK);
        assert(row == 0 && scratch.count == kept);
        if (kept == 2) assert(((int32_t *)scratch.data)[0] == 20);
        assert(((int32_t *)scratch.data)[kept-1] == 11+i);
    }
    lie_session_buffer_release(&scratch);
    lie_qwen_session_host_release(&host);
}
static void finish_cases(void) {
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    lie_qwen_mtp_length length;
    lie_qwen_mtp_length_init(&length, 7, 1);
    const int32_t prompt = 5;
    assert(lie_session_buffer_append(&host.tokens, &prompt, 1) == LIE_OK);
    const int32_t chain[] = {10, 20, 30};
    lie_qwen_decode_finish_state state = {
        .chain = chain, .chain_count = 3, .base = 1,
        .speculative = true, .gpu_greedy = true
    };
    verify_fixture v = {.match_chain = true, .value = 1.0f};
    finish_fixture f = {0};
    commit_fixture c = {.host = &host};
    assert(lie_qwen_decode_finish(&host, &length, &state,
        verify_leaf, &v, finish_leaf, &f, commit_leaf, &c, NULL) == LIE_OK);
    assert(state.keep == 3 && state.commit_attempted && !state.stop &&
        f.count == 3 && f.events[0] == LIE_QWEN_FINISH_SET_STOP &&
        f.events[1] == LIE_QWEN_FINISH_ROLLBACK &&
        f.events[2] == LIE_QWEN_FINISH_COPY_LOGITS &&
        host.tokens.count == 4 && c.result_count == 3);
    state.base = 4;
    v = (verify_fixture){.token = 42, .accepted = false};
    f = (finish_fixture){.fail_at = LIE_QWEN_FINISH_ROLLBACK};
    c = (commit_fixture){.host = &host};
    state.gpu_greedy = false;
    state.sampled = true;
    assert(lie_qwen_decode_finish(&host, &length, &state,
        verify_leaf, &v, finish_leaf, &f, commit_leaf, &c, NULL) ==
        LIE_BACKEND_FAILED);
    assert(state.keep == 1 && state.has_correction &&
        !state.commit_attempted && f.count == 2 && c.count == 0 &&
        host.tokens.count == 4);
    f = (finish_fixture){0};
    v = (verify_fixture){.token = 42, .accepted = false};
    assert(lie_qwen_decode_finish(&host, &length, &state,
        verify_leaf, &v, finish_leaf, &f, commit_leaf, &c, NULL) == LIE_OK);
    assert(state.commit_attempted && state.has_correction &&
        state.correction == 42 && host.tokens.count == 5 &&
        c.count == 3 && c.events[2] == LIE_QWEN_DECODE_DEFER);
    state.base = 5;
    state.eager_correction = true;
    f = (finish_fixture){0};
    v = (verify_fixture){.token = 43, .accepted = false};
    c = (commit_fixture){.host = &host};
    assert(lie_qwen_decode_finish(&host, &length, &state,
        verify_leaf, &v, finish_leaf, &f, commit_leaf, &c, NULL) == LIE_OK);
    assert(state.correction_replayed && state.commit_attempted &&
        f.count == 4 && f.events[3] == LIE_QWEN_FINISH_REPLAY_CORRECTION &&
        host.tokens.count == 7 && ((int32_t *)host.tokens.data)[6] == 43 &&
        c.result_count == 2 && c.result[0] == 10 && c.result[1] == 43 &&
        c.count == 4 && c.events[2] == LIE_QWEN_DECODE_RESULT_APPEND &&
        c.events[3] == LIE_QWEN_DECODE_REWIND);
    state.base = 7;
    f = (finish_fixture){.fail_at = LIE_QWEN_FINISH_REPLAY_CORRECTION};
    v = (verify_fixture){.token = 44, .accepted = false};
    c = (commit_fixture){.host = &host};
    assert(lie_qwen_decode_finish(&host, &length, &state,
        verify_leaf, &v, finish_leaf, &f, commit_leaf, &c, NULL) ==
        LIE_BACKEND_FAILED);
    assert(!state.commit_attempted && !state.correction_replayed &&
        host.tokens.count == 7 && c.count == 0);
    const int32_t one[] = {50};
    state = (lie_qwen_decode_finish_state){
        .chain = one, .chain_count = 1, .base = 7
    };
    f = (finish_fixture){0};
    c = (commit_fixture){.host = &host};
    assert(lie_qwen_decode_finish(&host, &length, &state,
        NULL, NULL, NULL, NULL, commit_leaf, &c, NULL) == LIE_OK);
    assert(state.commit_attempted && f.count == 0 &&
        c.count == 2 && host.tokens.count == 8);
    lie_qwen_session_host_release(&host);
}
int main(void) {
    const lie_qwen_session_decode_operations ops = {prepare, forward, finish};
    for (unsigned failure = 0; failure <= 3; ++failure) {
        lie_qwen_session_host host;
        lie_qwen_session_host_init(&host);
        host.valid = true;
        fixture f = {.fail_at = failure, .has_work = true};
        assert(lie_qwen_session_decode(&host, &ops, &f, NULL) ==
               (failure ? LIE_BACKEND_FAILED : LIE_OK));
        assert(host.valid == (failure == 0));
        assert(f.count == (failure ? failure : 3));
        for (unsigned i = 0; i < f.count; ++i) assert(f.events[i] == i + 1);
        lie_qwen_session_host_release(&host);
    }
    lie_qwen_session_host host;
    lie_qwen_session_host_init(&host);
    host.valid = true;
    fixture empty = {.has_work = false};
    assert(lie_qwen_session_decode(&host, &ops, &empty, NULL) == LIE_OK);
    assert(host.valid && empty.count == 1 && empty.events[0] == 1);
    lie_error error = {0};
    assert(lie_qwen_session_decode(&host, NULL, &empty, &error) == LIE_INVALID);
    assert(host.valid && empty.count == 1);
    assert(!strcmp(error.message, "Invalid Qwen decode binding"));
    host.valid = false;
    memset(&error, 0, sizeof(error));
    assert(lie_qwen_session_decode(&host, &ops, &empty, &error) == LIE_INVALID);
    assert(empty.count == 1);
    assert(!strcmp(error.message,
        "session needs a successful Sync after a failed operation"));
    lie_qwen_session_host_release(&host);
    commit_cases();
    draft_replay_cases();
    pending_chain_cases();
    pending_state_cases();
    pending_proposal_storage_cases();
    batch_evaluate_publish_cases();
    snapshot_restore_commit_cases();
    prepare_cases();
    transition_case(1);
    transition_case(2);
    verify_cases();
    finish_cases();
    greedy_filter_cases();
    return 0;
}
