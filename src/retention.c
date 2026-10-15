/* SPDX-License-Identifier: MIT */
#include "retention.h"
#include <math.h>
#include <string.h>

/* Official antirez/ds4@fc80bd69 utility semantics; independently implemented.
 * See docs/reference/STATE.md for the pinned source and policy boundaries. */
static const lie_retention_rules default_rules = {
    .version = 1,
    .name = "ds4-time-token-byte-utility-v1",
    .half_life_seconds = LIE_CACHE_HALF_LIFE_SECONDS,
    .minimum_hits = 0.01,
    .anchor_factor = 2.0,
    .continued_min_factor = 0.05,
    .continued_hit_factor = 0.45
};

const lie_retention_rules *lie_retention_default_rules(void) {
    return &default_rules;
}

static double recent(const lie_retention_rules *rules,
                     const lie_retention *p, uint64_t clock) {
    uint64_t used = p->touched ? p->touched : p->created;
    if (!used) return 0;
    uint64_t elapsed = clock > used ? clock - used : 0;
    double h = p->hits * exp2(-(double)elapsed / (double)rules->half_life_seconds);
    return h < rules->minimum_hits ? 0 : h;
}

void lie_retention_init(lie_retention *p, uint64_t clock, bool continuation) {
    *p = (lie_retention){.touched = clock, .created = clock,
        .reason = continuation ? LIE_CACHE_CONTINUED : LIE_CACHE_COLD};
}

void lie_retention_hit(lie_retention *p, uint64_t clock) {
    if (p->hits < UINT32_MAX) ++p->hits;
    p->touched = clock;
}

double lie_retention_score_with_rules(const lie_retention_rules *rules,
        const lie_retention *p, uint64_t clock, uint64_t tokens,
        uint64_t bytes, bool superseded) {
    if (!LIE_CACHE_UTILITY || !p || !rules || !rules->half_life_seconds ||
        !bytes || !tokens) return 0;
    double h = recent(rules, p, clock);
    double value = (1 + h) * (double)tokens / (double)bytes;
    if (p->reason == LIE_CACHE_COLD || p->reason == LIE_CACHE_EVICT ||
        p->reason == LIE_CACHE_SHUTDOWN) value *= rules->anchor_factor;
    if (p->reason == LIE_CACHE_CONTINUED && superseded)
        value *= rules->continued_min_factor + rules->continued_hit_factor * h / (h + 1);
    return value;
}

double lie_retention_score(const lie_retention *p, uint64_t clock,
                          uint64_t tokens, uint64_t bytes, bool superseded) {
    return lie_retention_score_with_rules(&default_rules, p, clock, tokens, bytes, superseded);
}

bool lie_retention_supersedes(bool same_scope, uint32_t stored_context,
        uint32_t incoming_context, const lie_cache_metadata *stored,
        const lie_cache_metadata *incoming, bool physical_prefix) {
    if (!same_scope || incoming_context > stored_context) return false;
    uint32_t old_flags = stored ? stored->flags : 0;
    uint32_t new_flags = incoming ? incoming->flags : 0;
    if ((old_flags & 6u) != (new_flags & 6u)) return false;
    size_t old_bytes = stored ? stored->text_bytes : 0;
    size_t new_bytes = incoming ? incoming->text_bytes : 0;
    if (old_bytes || new_bytes)
        return old_bytes && old_bytes < new_bytes && stored->text && incoming->text &&
               !memcmp(stored->text, incoming->text, old_bytes);
    return physical_prefix;
}

lie_retention_rank lie_retention_rank_entry(const lie_retention *p, uint64_t clock,
        uint64_t tokens, uint64_t bytes, bool superseded, uint64_t age,
        bool protected_entry) {
    return (lie_retention_rank){.eligible = !protected_entry, .age = age,
        .score = protected_entry ? 0 : lie_retention_score(p, clock, tokens, bytes, superseded)};
}

bool lie_retention_precedes(lie_retention_rank candidate, lie_retention_rank selected) {
    if (!candidate.eligible) return false;
    if (!selected.eligible) return true;
    if (LIE_CACHE_UTILITY && candidate.score != selected.score)
        return candidate.score < selected.score;
    return candidate.age < selected.age;
}

const char *lie_retention_policy(void) {
    return LIE_CACHE_UTILITY ? default_rules.name : "lru";
}
