/* SPDX-License-Identifier: MIT */
/* Test-only. One core owner, one cohort, no warmups. Collect under the
 * synchronous dispatcher and print after owner retirement at process exit.
 * Never use timings from this instrumented executable for speed claims. */
#include "lie/inference.h"
#include "lie/qwen_session_control.h"
#include "lie/qwen_mtp_length.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

enum { USERS = 8, LIMIT = USERS * 128 };
typedef struct {
    unsigned group, index, size, channel;
    uint32_t base, limit, width, drafts, seeded, serial, vector;
    int32_t anchor;
    lie_mtp_outcome result;
} observation;

static observation entries[LIMIT];
static unsigned count, groups, channels, invalid;
static uintptr_t flows[USERS];
static _Thread_local observation prepared[USERS];
static _Thread_local unsigned seen, active;

static void flush_rows(void) {
    if (invalid) fputs("G01_SSD_INVALID\n", stderr);
    for (unsigned i = 0; i < count; ++i) {
        const observation *r = &entries[i];
        const lie_mtp_outcome *out = &r->result;
        fprintf(stderr, "G01_SSD_ROW [%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%" PRId32
                ",%" PRIu64 ",%" PRIu64 ",%u,[",
                r->group, r->index, r->size, r->channel, r->base, r->limit, r->width,
                r->drafts, r->seeded, r->serial, r->vector, r->anchor,
                out->drafted, out->accepted, out->position);
        for (unsigned j = 0; j < out->emitted; ++j)
            fprintf(stderr, "%s%" PRId32, j ? "," : "", out->tokens[j]);
        fputs("]]\n", stderr);
    }
    fprintf(stderr, "G01_SSD_END [%u,%u,%u]\n", groups, count, channels);
}

lie_status __real_lie_qwen_decode_prepare(lie_qwen_mtp_length *,
    lie_qwen_decode_prepare_state *, lie_qwen_decode_prepare_leaf, void *, lie_error *);

lie_status __wrap_lie_qwen_decode_prepare(lie_qwen_mtp_length *policy,
    lie_qwen_decode_prepare_state *row, lie_qwen_decode_prepare_leaf leaf,
    void *context, lie_error *error) {
    if (!active)
        return __real_lie_qwen_decode_prepare(policy, row, leaf, context, error);
    if (seen >= USERS) {
        invalid = 1;
        return __real_lie_qwen_decode_prepare(policy, row, leaf, context, error);
    }
    observation *r = &prepared[seen++];
    r->seeded = policy->ds4_seeded;
    r->serial = policy->ds4_cycle_enabled;
    r->vector = row->has_batch_drafts;
    r->drafts = row->batch_drafts;
    r->limit = (uint32_t)row->max_tokens;
    lie_status status = __real_lie_qwen_decode_prepare(policy, row, leaf, context, error);
    r->base = row->base;
    r->width = (uint32_t)row->width;
    r->anchor = row->anchor;
    return status;
}

lie_status __real_lie_inference_run(lie_inference_batch *, lie_error *);

lie_status __wrap_lie_inference_run(lie_inference_batch *batch, lie_error *error) {
    if (active || invalid || batch->selected > USERS || count + batch->selected > LIMIT ||
        (!groups && atexit(flush_rows))) {
        invalid = 1;
        return __real_lie_inference_run(batch, error);
    }
    active = 1;
    seen = 0;
    lie_status status = __real_lie_inference_run(batch, error);
    active = 0;
    if (status != LIE_OK) return status;
    ++groups;
    if (seen && seen != batch->selected) {
        invalid = 1;
        return status;
    }
    unsigned idx = 0;
    for (size_t i = 0; i < batch->count; ++i) {
        const lie_inference_row *row = &batch->rows[i];
        if (!row->selected) continue;
        unsigned channel = 0;
        while (channel < channels && flows[channel] != (uintptr_t)row->flow) ++channel;
        if (channel == channels) {
            if (channels >= USERS) {
                invalid = 1;
                return status;
            }
            flows[channels++] = (uintptr_t)row->flow;
        }
        observation *r = &entries[count++];
        if (seen) *r = prepared[idx];
        else {
            /* The all-clipped call may use the ordinary one-token entry. */
            r->limit = (uint32_t)row->reservation.tokens;
            r->base = row->position;
            r->anchor = row->burst.tokens[0];
        }
        r->index = idx++;
        r->group = groups;
        r->size = (unsigned)batch->selected;
        r->channel = channel;
        r->result = row->burst;
        if (r->base != row->position || r->limit != row->reservation.tokens ||
            r->result.status != LIE_OK || !r->result.emitted ||
            r->anchor != r->result.tokens[0]) invalid = 1;
        if (r->result.emitted > LIE_MTP_MAX_OUTPUT) {
            invalid = 1;
            r->result.emitted = 0;
        }
    }
    return status;
}
