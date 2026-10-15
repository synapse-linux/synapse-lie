/* SPDX-License-Identifier: MIT */
#include "retention.h"
#include <math.h>
#include <string.h>
static double recent(const lie_retention *p, uint64_t clock) {
  uint64_t used = p->touched ? p->touched : p->created;
  if (!used)
    return 0;
  uint64_t elapsed = clock > used ? clock - used : 0;
  double h =
      p->hits * exp2(-(double)elapsed / (double)LIE_CACHE_HALF_LIFE_SECONDS);
  return h < 0.01 ? 0 : h;
}
void lie_retention_init(lie_retention *p, uint64_t clock, bool continuation) {
  *p = (lie_retention){.touched = clock,
                       .created = clock,
                       .reason =
                           continuation ? LIE_CACHE_CONTINUED : LIE_CACHE_COLD};
}
void lie_retention_hit(lie_retention *p, uint64_t clock) {
  if (p->hits < UINT32_MAX)
    ++p->hits;
  p->touched = clock;
}
double lie_retention_score(const lie_retention *p, uint64_t clock,
                           uint64_t tokens, uint64_t bytes, bool superseded) {
  if (!LIE_CACHE_UTILITY)
    return 0;
  if (!bytes || !tokens)
    return 0;
  double h = recent(p, clock), value = (1 + h) * (double)tokens / (double)bytes;
  if (p->reason == LIE_CACHE_COLD || p->reason == LIE_CACHE_EVICT ||
      p->reason == LIE_CACHE_SHUTDOWN)
    value *= 2;
  if (p->reason == LIE_CACHE_CONTINUED && superseded)
    value *= 0.05 + 0.45 * h / (h + 1);
  return value;
}
const char *lie_retention_policy(void) {
  return LIE_CACHE_UTILITY ? "ds4-time-token-byte-utility-v1" : "lru";
}
static unsigned rank(uint32_t r) {
  return r == LIE_CACHE_RETENTION_BACKGROUND      ? 0
         : r == LIE_CACHE_RETENTION_FOREGROUND    ? 2
         : r == LIE_CACHE_RETENTION_STABLE_PREFIX ? 3
                                                  : 1;
}
uint32_t lie_retention_promote(uint32_t old, uint32_t incoming) {
  return rank(old) >= rank(incoming) ? old : incoming;
}
static bool session(const lie_retention_candidate *c) {
  const lie_cache_metadata *m = c->metadata;
  return c->present && m &&
         (m->retention == LIE_CACHE_RETENTION_BACKGROUND ||
          m->retention == LIE_CACHE_RETENTION_FOREGROUND) &&
         lie_cache_session_valid(m->session_sha);
}
static uint64_t used(lie_retention_candidate c) {
  return c.metadata->last_used ? c.metadata->last_used : c.metadata->created_at;
}
static bool older(lie_retention_candidate a, lie_retention_candidate b) {
  if (used(a) != used(b))
    return used(a) < used(b);
  if (a.metadata->created_at != b.metadata->created_at)
    return a.metadata->created_at < b.metadata->created_at;
  return a.key && b.key ? strcmp(a.key, b.key) < 0 : a.age < b.age;
}
size_t lie_retention_victim(const void *owner, size_t count,
                            lie_retention_candidate_fn get, bool prioritized,
                            uint32_t context,
                            const lie_cache_metadata *incoming) {
  size_t best = SIZE_MAX;
  lie_retention_candidate selected = {0};
  if (prioritized && context && incoming) {
    for (size_t i = 0; i < count; ++i) {
      lie_retention_candidate c = get(owner, i, false);
      if (!c.eligible || !session(&c))
        continue;
      uint64_t total = 0;
      for (size_t j = 0; j < count; ++j) {
        lie_retention_candidate peer = get(owner, j, false);
        if (session(&peer) &&
            !strcmp(c.metadata->session_sha, peer.metadata->session_sha)) {
          if (peer.tokens > UINT64_MAX - total)
            return SIZE_MAX;
          total += peer.tokens;
        }
      }
      if (total > context && (best == SIZE_MAX || older(c, selected))) {
        best = i;
        selected = c;
      }
    }
    if (best != SIZE_MAX)
      return best;
  }
  for (size_t i = 0; i < count; ++i) {
    lie_retention_candidate c = get(owner, i, true);
    if (!c.present || !c.eligible)
      continue;
    unsigned r = prioritized ? rank(c.metadata->retention) : 0,
             previous = prioritized ? rank(selected.metadata
                                               ? selected.metadata->retention
                                               : 0)
                                    : 0;
    if (prioritized && incoming && r > rank(incoming->retention))
      continue;
    if (best == SIZE_MAX || r < previous ||
        (r == previous && (LIE_CACHE_UTILITY ? (c.score < selected.score ||
                                                (c.score == selected.score &&
                                                 c.age < selected.age))
                                             : c.age < selected.age))) {
      best = i;
      selected = c;
    }
  }
  if (best == SIZE_MAX && prioritized && incoming &&
      incoming->retention == LIE_CACHE_RETENTION_BACKGROUND) {
    for (size_t i = 0; i < count; ++i) {
      lie_retention_candidate c = get(owner, i, false);
      if (c.present && c.eligible &&
          c.metadata->retention == LIE_CACHE_RETENTION_FOREGROUND &&
          (best == SIZE_MAX || older(c, selected))) {
        best = i;
        selected = c;
      }
    }
  }
  return best;
}
