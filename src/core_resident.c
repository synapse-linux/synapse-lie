/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "lie/live_session.h"
#include <stdlib.h>
#include <string.h>

/* Common session ownership, independent of HTTP and snapshot storage. A slot
 * is either attached to one active job or idle here, never both. No rewind is
 * assumed: the COMPLETE saved history must prefix the next request. */
static bool eligible(const lie_core *w, const lie_job *j) {
  return !w->steering_path && !j->schedule && !j->request.image_count &&
         !j->request.cache.text_bytes && !(j->request.cache.flags & 6u);
}

bool lie_core_resident_text(const lie_core *w, const lie_job *j) {
  return w->live_supported && eligible(w,j) &&
         j->request.kind != LIE_INPUT_TOKENS;
}

static lie_status close_slot(lie_core *w, lie_resident_slot *slot, lie_error *error) {
  lie_status rc = lie_core_sequence_retire(w, &slot->sequence, NULL,
                                          &slot->tokens, &slot->text, error);
  free(slot->tokens);
  free(slot->text);
  memset(slot, 0, sizeof(*slot));
  return rc;
}

lie_status lie_core_resident_close(lie_core *w, lie_error *error) {
  lie_status result = LIE_OK;
  for (size_t i = 0; i < w->options.max_active; ++i) {
    lie_error next = {0};
    lie_status rc = close_slot(w, &w->resident[i], &next);
    if (rc != LIE_OK) {
      lie_core_append_lifecycle_error(error, &next, "resident close",
                                      "resident_close_failed");
      result = rc;
    }
  }
  return result;
}

lie_status lie_core_resident_acquire(lie_core *w, lie_job *j,
                                    lie_sequence **out, lie_error *error) {
  size_t best = SIZE_MAX, victim = SIZE_MAX, idle = 0;
  uint64_t now = lie_cache_now();
  for (size_t i = 0; i < w->options.max_active; ++i) {
    lie_resident_slot *s = &w->resident[i];
    if (!s->sequence) continue;
    ++idle;
    bool stale = now > s->used && now - s->used > 3600;
    lie_resident_slot *v = victim == SIZE_MAX ? NULL : &w->resident[victim];
    bool v_stale = v && now > v->used && now - v->used > 3600;
    /* Old stale slots first; otherwise the smallest checkpoint. Age does not
     * invalidate an otherwise compatible live prefix. */
    if (!v || (stale && !v_stale) ||
        (stale && v_stale && s->used < v->used) ||
        (!stale && !v_stale && s->count < v->count)) victim = i;
    if (!eligible(w, j) || memcmp(s->scope, j->cache_scope, 32) ||
        ((s->flags ^ j->request.cache.flags) & 6u)) continue;
    bool exact = s->count <= j->tokens &&
                 !memcmp(s->tokens, j->prompt, s->count * sizeof(*s->tokens));
    size_t key_bytes = 0;
    const char *key = lie_core_cache_lookup_text(j, &key_bytes);
    bool text = j->text_lookup && s->text_bytes && s->text_bytes <= key_bytes &&
                !memcmp(s->text, key, s->text_bytes);
    if ((exact || text) &&
        (best == SIZE_MAX || s->count > w->resident[best].count)) best = i;
  }
  if (best != SIZE_MAX) {
    lie_resident_slot *s = &w->resident[best];
    bool exact = s->count <= j->tokens &&
                 !memcmp(s->tokens, j->prompt, s->count * sizeof(*s->tokens));
    lie_cache_metadata m = {.text=s->text, .text_bytes=s->text_bytes,
                            .flags=s->flags};
    if (exact || lie_core_rebase_prompt(w, j, s->tokens, s->count, &m)) {
      lie_status rc = lie_sequence_live_begin(s->sequence, s->tokens, s->count,
                                              error);
      if (rc != LIE_OK) {
        lie_error close_error = {0};
        if (close_slot(w, s, &close_error) != LIE_OK) {
          lie_core_append_lifecycle_error(error, &close_error, "resident close",
                                          "resident_close_failed");
          return LIE_BACKEND_FAILED;
        }
        return rc;
      }
      *out = s->sequence;
      j->fed = j->position = (uint32_t)s->count;
      j->info.cached_tokens = j->info.live_cached_tokens = (unsigned)s->count;
      j->cache_checked = j->ssd_checked = true;
      free(s->tokens); free(s->text); memset(s, 0, sizeof(*s));
      pthread_mutex_lock(&w->gate);
      lie_throughput_cache(&w->throughput, j->fed);
      pthread_mutex_unlock(&w->gate);
      return LIE_OK;
    }
  }
  /* max_active is the TOTAL device session reservation, including idle slots.
   * Creating a cold sequence never temporarily allocates an extra GPU slot. */
  if (idle + lie_core_owner_snapshot(w).active >= w->options.max_active && victim != SIZE_MAX) {
    lie_status rc = close_slot(w, &w->resident[victim], error);
    if (rc != LIE_OK) return LIE_BACKEND_FAILED;
  }
  lie_status rc = lie_sequence_create(w->model, out, error);
  if (rc == LIE_OK && eligible(w, j)) {
    lie_error ignored = {0};
    w->live_supported = lie_sequence_live_check(*out, NULL, 0, &ignored) == LIE_OK;
  }
  return rc;
}

lie_status lie_core_resident_retain(lie_core *w, lie_job *j, lie_sequence **seq,
                                   lie_job_finish finish, lie_error *error) {
  if (!w->live_supported || !eligible(w, j) || atomic_load(&w->stop) ||
      atomic_load(&j->cancel) ||
      (finish != LIE_FINISH_STOP && finish != LIE_FINISH_LENGTH)) return LIE_OK;
  if (!j->position || j->position != j->tokens + j->info.output_tokens)
    return LIE_OK;
  size_t index = 0;
  while (index < w->options.max_active && w->resident[index].sequence) ++index;
  if (index == w->options.max_active) return LIE_OK;
  int32_t *tokens = malloc(j->position * sizeof(*tokens));
  if (!tokens) return LIE_OK; /* Retention is optional, before mutation. */
  memcpy(tokens, j->prompt, j->tokens * sizeof(*tokens));
  memcpy(tokens + j->tokens, j->output_ids,
         j->info.output_tokens * sizeof(*tokens));
  lie_status rc = lie_sequence_live_check(*seq, tokens, j->position, error);
  if (rc != LIE_OK) {
    free(tokens);
    return rc == LIE_UNSUPPORTED || rc == LIE_CANCELLED ? LIE_OK : rc;
  }
  lie_resident_slot *s = &w->resident[index];
  s->sequence = *seq; *seq = NULL;
  s->tokens = tokens; s->count = j->position; s->used = lie_cache_now();
  s->flags = j->request.cache.flags;
  memcpy(s->scope, j->cache_scope, 32);
  if (j->text_complete) {
    s->text = j->rendered; s->text_bytes = j->rendered_bytes;
    j->rendered = NULL; j->rendered_bytes = j->rendered_capacity = 0;
  }
  return LIE_OK;
}
