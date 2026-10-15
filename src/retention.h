/* SPDX-License-Identifier: MIT */
#ifndef LIE_RETENTION_H
#define LIE_RETENTION_H
#include "lie/cache_policy.h"
/* Advisory utility; callers supply UTC seconds. Backward clock jumps do not
 * increase hits. This state is independent of numerical compatibility. */
typedef struct { uint64_t touched, created; uint32_t hits, reason; } lie_retention;
/* Versioned internal policy. No client priority or storage-format field is
 * implied. New utility rules belong here, not in RAM/SSD or HTTP branches. */
typedef struct {
    unsigned version;
    const char *name;
    uint64_t half_life_seconds;
    double minimum_hits, anchor_factor, continued_min_factor, continued_hit_factor;
} lie_retention_rules;
const lie_retention_rules *lie_retention_default_rules(void);
double lie_retention_score_with_rules(const lie_retention_rules *,const lie_retention *,
                                     uint64_t clock,uint64_t tokens,uint64_t bytes,bool superseded);
/* Storage owners prove scope equality and physical-prefix equivalence. Text
 * prefixes, visibility and context dominance use this common relation. */
bool lie_retention_supersedes(bool same_scope,uint32_t stored_context,uint32_t incoming_context,
                             const lie_cache_metadata *stored,const lie_cache_metadata *incoming,
                             bool physical_prefix);
typedef struct { bool eligible; double score; uint64_t age; } lie_retention_rank;
lie_retention_rank lie_retention_rank_entry(const lie_retention *,uint64_t clock,
    uint64_t tokens,uint64_t bytes,bool superseded,uint64_t age,bool protected_entry);
bool lie_retention_precedes(lie_retention_rank candidate,lie_retention_rank selected);
void lie_retention_init(lie_retention *,uint64_t clock,bool continuation);
void lie_retention_hit(lie_retention *,uint64_t clock);
double lie_retention_score(const lie_retention *,uint64_t clock,uint64_t tokens,uint64_t bytes,bool superseded);
const char *lie_retention_policy(void);
#endif
