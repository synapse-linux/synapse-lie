/* SPDX-License-Identifier: MIT */
#ifndef LIE_RETENTION_H
#define LIE_RETENTION_H
#include "lie/cache_policy.h"
/* Advisory utility; callers supply UTC seconds. Backward clock jumps do not
 * increase hits. This state is independent of numerical compatibility. */
typedef struct {
  uint64_t touched, created;
  uint32_t hits, reason;
} lie_retention;
void lie_retention_init(lie_retention *, uint64_t clock, bool continuation);
void lie_retention_hit(lie_retention *, uint64_t clock);
double lie_retention_score(const lie_retention *, uint64_t clock,
                           uint64_t tokens, uint64_t bytes, bool superseded);
const char *lie_retention_policy(void);
/* One pressure-only selector for RAM and SSD. Callers retain ownership and
 * enforce byte budgets. Protected records count toward session totals but can
 * never be selected. No session data participates in numerical compatibility.
 */
typedef struct {
  const lie_cache_metadata *metadata;
  uint64_t tokens, age;
  double score;
  const char *key;
  bool present, eligible;
} lie_retention_candidate;
typedef lie_retention_candidate (*lie_retention_candidate_fn)(const void *,
                                                              size_t,
                                                              bool score);
size_t lie_retention_victim(const void *, size_t, lie_retention_candidate_fn,
                            bool prioritized, uint32_t context,
                            const lie_cache_metadata *incoming);
uint32_t lie_retention_promote(uint32_t previous, uint32_t incoming);
#endif
