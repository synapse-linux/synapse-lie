/* SPDX-License-Identifier: MIT */
#include "lie/reasoning.h"
#include <string.h>
void lie_reasoning_decoder_init(lie_reasoning_decoder *s, bool thinking) {
  if (s)
    *s = (lie_reasoning_decoder){.active = thinking};
}
bool lie_reasoning_feed(lie_reasoning_decoder *s, const char *input, size_t n,
                        bool final, char *thought, char *answer,
                        size_t capacity, size_t *tn, size_t *an) {
  static const char close[] = "</think>";
  if (!s || (!input && n) || !tn || !an ||
      s->pending_bytes >= sizeof(close) - 1 || n > capacity ||
      sizeof(close) - 1 > capacity - n)
    return false;
  *tn = *an = 0;
  if (!s->active && !s->pending_bytes) {
    if (answer && n)
      memcpy(answer, input, n);
    *an = n;
    return true;
  }
  for (size_t i = 0; i < n; ++i) {
    if (!s->active) {
      if (answer)
        answer[(*an)] = input[i];
      ++*an;
      continue;
    }
    s->pending[s->pending_bytes++] = input[i];
    while (s->pending_bytes && memcmp(s->pending, close, s->pending_bytes)) {
      if (thought)
        thought[*tn] = s->pending[0];
      ++*tn;
      memmove(s->pending, s->pending + 1, --s->pending_bytes);
    }
    if (s->pending_bytes == sizeof(close) - 1) {
      s->active = false;
      s->pending_bytes = 0;
    }
  }
  if (final && s->pending_bytes) {
    if (thought)
      memcpy(thought + *tn, s->pending, s->pending_bytes);
    *tn += s->pending_bytes;
    s->pending_bytes = 0;
  }
  return true;
}
