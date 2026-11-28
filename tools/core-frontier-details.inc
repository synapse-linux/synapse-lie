/* SPDX-License-Identifier: MIT */
/* Borrow the sampler's dense F32 row in the existing core callback. */
#define AR_FRONTIER_MAX 128u

typedef struct {
    char hash[65];
    uint32_t position, selected, best, runner_up, deferred;
    float selected_logit, best_logit, runner_up_logit;
    size_t vocabulary;
} ar_frontier;

typedef struct {
    unsigned count, limit;
    bool invalid;
    ar_frontier rows[AR_FRONTIER_MAX];
} ar_frontier_details;

static void capture_ar_frontier(void *context, const lie_core_sampling_event *event) {
    ar_frontier_details *details = context;
    if (event->kind == LIE_CORE_SAMPLING_MISSED)
        details->invalid = true;
    if (event->kind != LIE_CORE_SAMPLING_DECISION || details->invalid)
        return;
    const lie_sampling_observation *row = event->decision;
    if (!row || row->kind != LIE_SAMPLING_OBSERVE_TARGET_DRAW || event->forced ||
        row->logit_ids || !row->logits || row->logit_count < 2 ||
        row->logit_count > 1048576 || row->token >= row->logit_count ||
        details->count >= details->limit) {
        details->invalid = true;
        return;
    }

    uint32_t best = 0, second = 0;
    for (uint32_t k = 0; k < row->logit_count; ++k) {
        const float v = row->logits[k];
        if (!isfinite(v)) {
            details->invalid = true;
            return;
        }
        if (v > row->logits[best]) {
            second = best;
            best = k;
        } else if (k != best && (second == best || v > row->logits[second])) {
            second = k;
        }
    }

    ar_frontier *item = &details->rows[details->count];
    if (!nb_hash(row->logits, row->logit_count * sizeof(float), item->hash)) {
        details->invalid = true;
        return;
    }
    ++details->count;
    item->position = event->position_before;
    item->deferred = row->deferred;
    item->selected = row->token;
    item->best = best;
    item->runner_up = second;
    item->selected_logit = row->logits[row->token];
    item->best_logit = row->logits[best];
    item->runner_up_logit = row->logits[second];
    item->vocabulary = row->logit_count;
}

/* The caller has stopped the core so every borrowed callback is retired. */
static bool emit_ar_frontiers(FILE *f, const ar_frontier_details *details,
                             const lie_core_sampling_info *info, const int32_t *ids,
                             size_t count, unsigned prompt_tokens) {
    bool complete = !details->invalid && !info->capture_failed && !info->missed_events &&
                    !info->incomplete_scopes && details->count == details->limit &&
                    count == details->count;
    bool same_ids = count == details->count && (!count || ids);
    for (unsigned i = 0; i < details->count; ++i) {
        const ar_frontier *r = &details->rows[i];
        complete = complete && r->position == prompt_tokens + i;
        same_ids = same_ids && r->selected == (uint32_t)ids[i];
        json_object *j = event("ar_frontier");
        number(j, "position", r->position);
        number(j, "vocabulary", r->vocabulary);
        text(j, "full_logits_sha256", r->hash);
        number(j, "selected_id", r->selected);
        number(j, "argmax_id", r->best);
        number(j, "runner_up_id", r->runner_up);
        json_object_object_add(j, "selected_logit", json_object_new_double(r->selected_logit));
        json_object_object_add(j, "argmax_logit", json_object_new_double(r->best_logit));
        json_object_object_add(j, "runner_up_logit", json_object_new_double(r->runner_up_logit));
        json_object_object_add(j, "deferred", json_object_new_boolean(r->deferred));
        if (!emit(f, j)) return false;
    }
    json_object *j = event("ar_frontier_summary");
    number(j, "captured_tokens", details->count);
    number(j, "expected_tokens", details->limit);
    number(j, "missed_events", info->missed_events);
    number(j, "incomplete_scopes", info->incomplete_scopes);
    json_object_object_add(j, "complete", json_object_new_boolean(complete));
    json_object_object_add(j, "selected_matches_output", json_object_new_boolean(same_ids));
    return emit(f, j) && complete && same_ids;
}
