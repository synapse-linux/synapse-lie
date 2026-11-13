/* SPDX-License-Identifier: MIT */
#include "prefix_support_trace.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void lie_qual_prefix_support_destroy(lie_qual_prefix_support *s) {
    if (!s) return;
    lie_dry_destroy(s->dry);
    free(s->entries.entries);
    memset(s, 0, sizeof(*s));
}

bool lie_qual_prefix_support_init(lie_qual_prefix_support *s, size_t vocabulary,
    uint32_t stop, const lie_dry_breaker *breakers, size_t breaker_count,
    const uint32_t *prompt, size_t prompt_count, size_t expected) {
    if (!s) return false;
    *s = (lie_qual_prefix_support){.failed = true};
    if (vocabulary < 2 || vocabulary > 1048576 || stop >= vocabulary ||
        !prompt || !prompt_count || prompt_count > 1048576 ||
        !expected || expected > 1048576) return false;
    lie_dry_options options;
    lie_dry_options_init(&options);
    options.multiplier = 1;
    options.base = 1.75f;
    options.allowed_length = 2;
    options.penalty_last_n = 64;
    if (lie_dry_create(&options, (uint32_t)vocabulary, breakers, breaker_count,
        32u * 1024u * 1024u, &s->dry) != LIE_DRY_OK) return false;
    if (lie_dry_reset(s->dry, prompt, prompt_count) != LIE_DRY_OK) return false;
    s->entries.entries = calloc(vocabulary, sizeof(*s->entries.entries));
    if (!s->entries.entries) return false;
    s->entries.capacity = vocabulary;
    s->vocabulary = vocabulary;
    s->stop = stop;
    s->expected = expected;
    s->failed = false;
    return true;
}

bool lie_qual_prefix_support_add(lie_qual_prefix_support *s, size_t ordinal,
    const float *logits, size_t count, uint32_t accepted,
    lie_qual_prefix_support_row *out) {
    if (!s || s->failed) return false;
    if (s->sealed || !out || !logits || count != s->vocabulary ||
        accepted >= count || ordinal != s->completed || s->completed >= s->expected) {
        s->failed = true;
        return false;
    }
    for (size_t i = 0; i < count; ++i) if (!isfinite(logits[i])) {
        s->failed = true;
        return false;
    }
    lie_qual_prefix_support_row row = {.raw_rank = 1, .adjusted_rank = 1,
        .accepted_is_stop = accepted == s->stop};
    lie_dry_prepare(s->dry);
    float selected = lie_dry_adjust(s->dry, accepted, logits[accepted]);
    for (size_t i = 0; i < count; ++i) {
        float adjusted = lie_dry_adjust(s->dry, (uint32_t)i, logits[i]);
        row.raw_rank += logits[i] > logits[accepted] ||
            (logits[i] == logits[accepted] && i < accepted);
        row.adjusted_rank += adjusted > selected ||
            (adjusted == selected && i < accepted);
        row.dry_changed |= memcmp(logits + i, &adjusted, sizeof(adjusted)) != 0;
    }
    lie_sampling_options options;
    lie_sampling_options_init(&options);
    options.temperature = 1;
    options.top_k = 20;
    options.top_p = .95f;
    /* Full-vocabulary target rows use the provider's dense distribution path.
     * Ranked compact proposal rows have a different normalization contract. */
    lie_sampling_row input = {.logits = logits, .count = count, .dry = s->dry};
    if (lie_sampling_build(&input, &options, &s->entries,
        &row.support_count) != LIE_SAMPLING_OK ||
        !row.support_count) {
        s->failed = true;
        return false;
    }
    row.accepted_probability = lie_sampling_distribution_probability(
        s->entries.entries, row.support_count, accepted);
    row.stop_probability = lie_sampling_distribution_probability(
        s->entries.entries, row.support_count, s->stop);
    if (lie_dry_accept(s->dry, &accepted, 1) != LIE_DRY_OK) {
        s->failed = true;
        return false;
    }
    ++s->completed;
    *out = row;
    return true;
}

bool lie_qual_prefix_support_finish(lie_qual_prefix_support *s) {
    if (!s || s->failed) return false;
    if (s->sealed || s->completed != s->expected) {
        s->failed = true;
        return false;
    }
    s->sealed = true;
    return true;
}
