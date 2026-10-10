/* SPDX-License-Identifier: MIT */
#include "lie/reasoning.h"
#include <string.h>
bool lie_reasoning_decoder_init_format(lie_reasoning_decoder *s, bool thinking,
                                 const lie_reasoning_format *format) {
  if (!s || (thinking &&
      (!lie_reasoning_format_valid(format) || !format->supported))) return false;
  lie_reasoning_decoder value = {.active = thinking};
  if (thinking) {
    value.close_bytes = strlen(format->close_marker);
    memcpy(value.close_marker, format->close_marker, value.close_bytes);
  }
  *s = value;
  return true;
}
bool lie_reasoning_feed(lie_reasoning_decoder *s, const char *input, size_t n,
                        bool final, char *thought, char *answer,
                        size_t capacity, size_t *tn, size_t *an) {
  if (!s || (!input && n) || !tn || !an ||
      s->close_bytes > LIE_REASONING_MARKER_BYTES ||
      (s->active && !s->close_bytes) ||
      (s->pending_bytes && s->pending_bytes >= s->close_bytes) ||
      n > capacity || s->close_bytes > capacity - n)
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
    while (s->pending_bytes &&
           memcmp(s->pending, s->close_marker, s->pending_bytes)) {
      if (thought)
        thought[*tn] = s->pending[0];
      ++*tn;
      memmove(s->pending, s->pending + 1, --s->pending_bytes);
    }
    if (s->pending_bytes == s->close_bytes) {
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
