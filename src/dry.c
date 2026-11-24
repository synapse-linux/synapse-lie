/* SPDX-License-Identifier: MIT */
/* DRY semantics derived from llama.cpp f2918cabbffe8abf8e2a90c1c089085fa116c2cf,
 * MIT, Copyright (c) 2023-2026 The ggml authors.
 * See third_party/llama.cpp-NOTICE.
 * The reverse-Z formulation follows llama.cpp's credited public-domain
 * string-algorithms implementation; all storage and ownership here are C17. */
#include "lie/dry.h"
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

struct lie_dry_state {
  lie_dry_options options;
  uint32_t vocab;
  size_t bytes, count, next, breaker_count, touched_count;
  uint32_t *history, *z, *lengths, *touched;
  uint8_t *single;
  lie_dry_breaker *breakers;
  bool dirty;
};
void lie_dry_options_init(lie_dry_options *o) {
  if (!o) return;
  *o = (lie_dry_options){LIE_DRY_ABI, sizeof(*o), 0, 1.75f, 2, 64};
}
int lie_dry_options_valid(const lie_dry_options *o) {
  return o && o->abi_version == LIE_DRY_ABI && o->struct_bytes == sizeof(*o) &&
         isfinite(o->multiplier) && o->multiplier >= 0 &&
         isfinite(o->base) && o->base >= 1 &&
         o->allowed_length <= INT32_MAX && o->penalty_last_n <= INT32_MAX;
}
int lie_dry_enabled(const lie_dry_options *o) {
  return lie_dry_options_valid(o) && o->multiplier != 0 && o->penalty_last_n != 0;
}
static int breaker_cmp(const void *a, const void *b) {
  const lie_dry_breaker *x = a, *y = b;
  if (x->head != y->head) return x->head < y->head ? -1 : 1;
  if (x->tail_count != y->tail_count) return x->tail_count < y->tail_count ? -1 : 1;
  for (uint32_t i = 0; i < x->tail_count; ++i)
    if (x->tail[i] != y->tail[i]) return x->tail[i] < y->tail[i] ? -1 : 1;
  return 0;
}
static bool add_bytes(size_t *sum, size_t count, size_t size) {
  if (count > (SIZE_MAX - *sum) / size) return false;
  *sum += count * size;
  return true;
}
void lie_dry_destroy(lie_dry_state *s) {
  if (!s) return;
  free(s->history); free(s->z); free(s->lengths); free(s->touched);
  free(s->single); free(s->breakers); free(s);
}
size_t lie_dry_bytes(const lie_dry_state *s) { return s ? s->bytes : 0; }
uint32_t lie_dry_vocabulary(const lie_dry_state *s) { return s ? s->vocab : 0; }
lie_dry_history_view lie_dry_history(const lie_dry_state *s) {
  lie_dry_history_view view={0};
  if(!s||!s->count)return view;
  size_t cap=s->options.penalty_last_n,start=s->count==cap?s->next:0;
  size_t first=s->count<cap-start?s->count:cap-start;
  view.spans[0]=s->history+start;view.counts[0]=first;
  if(first<s->count){view.spans[1]=s->history;view.counts[1]=s->count-first;}
  return view;
}
void lie_dry_breakers_free(lie_dry_breaker *p) { free(p); }
static lie_dry_status append_breaker(lie_dry_breaker **p, size_t *n, size_t *cap,
                                    size_t max, const lie_dry_breaker *b) {
  /* Heads are visited in ascending order. Match duplicate tails only within
   * this head; prefix overlap from two breaker strings must not duplicate it. */
  for (size_t i=*n;i && (*p)[i-1].head==b->head;--i)
    if (!breaker_cmp(*p+i-1,b)) return LIE_DRY_OK;
  if (*n==*cap) {
    size_t next=*cap ? *cap*2 : 64;
    if (next>max) next=max;
    if (next<=*cap) return LIE_DRY_RESOURCE;
    void *grown=realloc(*p,next*sizeof(**p));
    if (!grown) return LIE_DRY_RESOURCE;
    *p=grown; *cap=next;
  }
  (*p)[(*n)++]=*b; return LIE_DRY_OK;
}
lie_dry_status lie_dry_compile_breakers(uint32_t vocab,
    const char *const *strings, size_t count, lie_dry_piece_fn piece,
    lie_dry_tail_fn tail, void *context, size_t max_bytes,
    lie_dry_breaker **records, size_t *record_count) {
  if (!records || !record_count) return LIE_DRY_INVALID;
  *records=NULL; *record_count=0;
  if (!vocab || !piece || !tail || (count && !strings) || count>16) return LIE_DRY_INVALID;
  size_t lens[16];
  for (size_t i=0;i<count;++i) {
    if (!strings[i]) return LIE_DRY_INVALID;
    lens[i]=strlen(strings[i]);
    if (!lens[i] || lens[i]>40) return LIE_DRY_INVALID;
  }
  if (!count) return LIE_DRY_OK;
  lie_dry_breaker *result=NULL;
  size_t n=0,cap=0,max=max_bytes/sizeof(*result);
  lie_dry_status rc=LIE_DRY_OK;
  for (uint32_t token=0;token<vocab;++token) {
    const char *word=NULL; size_t bytes=0;
    if (piece(context,token,&word,&bytes) || (bytes && !word)) {rc=LIE_DRY_INVALID;break;}
    for (size_t b=0;b<count;++b) {
      size_t len=lens[b]; int contains=0;
      for (size_t pos=0;len<=bytes && pos<=bytes-len;++pos)
        if (!memcmp(word+pos,strings[b],len)) {contains=1;break;}
      lie_dry_breaker entry={.head=token};
      if (contains) rc=append_breaker(&result,&n,&cap,max,&entry);
      else for (size_t pos=0;pos<bytes;++pos) {
        if (word[pos]!=strings[b][0]) continue;
        size_t matched=1;
        while (matched<len && matched<bytes-pos && word[pos+matched]==strings[b][matched]) ++matched;
        if (matched<bytes-pos && matched<len) continue;
        size_t used=0;
        if (tail(context,strings[b]+matched,len-matched,entry.tail,LIE_DRY_BREAKER_TAIL_MAX,&used) ||
            used>LIE_DRY_BREAKER_TAIL_MAX) {rc=LIE_DRY_INVALID;break;}
        entry.tail_count=(uint32_t)used;
        for (size_t k=0;k<used;++k) if(entry.tail[k]>=vocab) {rc=LIE_DRY_INVALID;break;}
        if(rc!=LIE_DRY_OK) break;
        rc=append_breaker(&result,&n,&cap,max,&entry);
        if(rc!=LIE_DRY_OK) break;
      }
      if(rc!=LIE_DRY_OK) break;
    }
    if(rc!=LIE_DRY_OK) break;
  }
  if(rc!=LIE_DRY_OK) {free(result);return rc;}
  *records=result; *record_count=n;return LIE_DRY_OK;
}
lie_dry_status lie_dry_create(const lie_dry_options *o, uint32_t vocab,
                              const lie_dry_breaker *breakers, size_t n,
                              size_t max_bytes, lie_dry_state **out) {
  if (!out) return LIE_DRY_INVALID;
  *out = NULL;
  if (!lie_dry_options_valid(o) || !vocab || (n && !breakers)) return LIE_DRY_INVALID;
  for (size_t i = 0; i < n; ++i) {
    if (breakers[i].head >= vocab || breakers[i].tail_count > LIE_DRY_BREAKER_TAIL_MAX)
      return LIE_DRY_INVALID;
    for (uint32_t k = 0; k < breakers[i].tail_count; ++k)
      if (breakers[i].tail[k] >= vocab) return LIE_DRY_INVALID;
  }
  if (!lie_dry_enabled(o)) return LIE_DRY_OK;
  size_t bytes = sizeof(lie_dry_state);
  if (!add_bytes(&bytes, o->penalty_last_n, sizeof(uint32_t) * 3) ||
      !add_bytes(&bytes, vocab, sizeof(uint32_t) + sizeof(uint8_t)) ||
      !add_bytes(&bytes, n, sizeof(*breakers)) || bytes > max_bytes)
    return LIE_DRY_RESOURCE;
  lie_dry_state *s = calloc(1, sizeof(*s));
  if (!s) return LIE_DRY_RESOURCE;
  s->options = *o; s->vocab = vocab; s->bytes = bytes; s->breaker_count = n;
  s->history = calloc(o->penalty_last_n, sizeof(*s->history));
  s->z = calloc(o->penalty_last_n, sizeof(*s->z));
  s->touched = calloc(o->penalty_last_n, sizeof(*s->touched));
  s->lengths = calloc(vocab, sizeof(*s->lengths));
  s->single = calloc(vocab, sizeof(*s->single));
  if (n) s->breakers = malloc(n * sizeof(*breakers));
  if (!s->history || !s->z || !s->touched || !s->lengths || !s->single || (n && !s->breakers)) {
    lie_dry_destroy(s); return LIE_DRY_RESOURCE;
  }
  if (n) {
    memcpy(s->breakers, breakers, n * sizeof(*breakers));
    qsort(s->breakers, n, sizeof(*breakers), breaker_cmp);
    for (size_t i = 0; i < n; ++i)
      if (!breakers[i].tail_count) s->single[breakers[i].head] = 1;
  }
  *out = s;
  return LIE_DRY_OK;
}
static uint32_t reverse_at(const lie_dry_state *s, size_t offset) {
  size_t cap = s->options.penalty_last_n;
  return s->history[(s->next + cap - 1 - offset) % cap];
}
static bool valid_ids(const lie_dry_state *s, const uint32_t *ids, size_t n) {
  if (n && !ids) return false;
  if (s) for (size_t i = 0; i < n; ++i) if (ids[i] >= s->vocab) return false;
  return true;
}
static void clear_lengths(lie_dry_state *s) {
  for (size_t i = 0; i < s->touched_count; ++i) s->lengths[s->touched[i]] = 0;
  s->touched_count = 0;
}
lie_dry_status lie_dry_accept(lie_dry_state *s, const uint32_t *ids, size_t n) {
  if (!valid_ids(s, ids, n)) return LIE_DRY_INVALID;
  if (!s || !n) return LIE_DRY_OK;
  size_t cap = s->options.penalty_last_n;
  /* A long accepted span only needs its tail; validate its complete input first. */
  if (n >= cap) {
    memcpy(s->history, ids + n - cap, cap * sizeof(*ids));
    s->count = cap; s->next = 0;
  } else for (size_t i = 0; i < n; ++i) {
    s->history[s->next] = ids[i]; s->next = (s->next + 1) % cap;
    if (s->count < cap) ++s->count;
  }
  s->dirty = true;
  return LIE_DRY_OK;
}
lie_dry_status lie_dry_reset(lie_dry_state *s, const uint32_t *ids, size_t n) {
  if (!valid_ids(s, ids, n)) return LIE_DRY_INVALID;
  if (!s) return LIE_DRY_OK;
  s->count = s->next = 0; clear_lengths(s); s->dirty = true;
  return lie_dry_accept(s, ids, n);
}
lie_dry_status lie_dry_clone(const lie_dry_state *s, lie_dry_state **out) {
  if (!out) return LIE_DRY_INVALID;
  *out = NULL;
  if (!s) return LIE_DRY_OK;
  lie_dry_state *copy;
  lie_dry_status rc = lie_dry_create(&s->options, s->vocab, s->breakers,
                                     s->breaker_count, s->bytes, &copy);
  if (rc != LIE_DRY_OK) return rc;
  memcpy(copy->history, s->history, s->options.penalty_last_n * sizeof(*s->history));
  copy->count = s->count; copy->next = s->next; copy->dirty = true;
  *out = copy;
  return LIE_DRY_OK;
}
static size_t breaker_start(const lie_dry_state *s, uint32_t head) {
  size_t lo = 0, hi = s->breaker_count;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (s->breakers[mid].head < head) lo = mid + 1; else hi = mid;
  }
  return lo;
}
void lie_dry_prepare(lie_dry_state *s) {
  if (!s || !s->dirty) return;
  clear_lengths(s); s->dirty = false;
  size_t n = s->count, allowed = s->options.allowed_length;
  if (n <= allowed) return;
  size_t limit = n;
  for (size_t i = 0; i < n; ++i) {
    uint32_t head = reverse_at(s, i);
    size_t longest = SIZE_MAX;
    for (size_t k = breaker_start(s, head); k < s->breaker_count && s->breakers[k].head == head; ++k) {
      const lie_dry_breaker *b = &s->breakers[k];
      if (b->tail_count > i || (longest != SIZE_MAX && b->tail_count <= longest)) continue;
      bool match = true;
      for (size_t j = 0; j < b->tail_count; ++j)
        if (b->tail[j] != reverse_at(s, i - j - 1)) { match = false; break; }
      if (match) longest = b->tail_count;
    }
    if (longest != SIZE_MAX) { limit = i - longest; break; }
  }
  if (limit < allowed) return;
  memset(s->z, 0, n * sizeof(*s->z));
  size_t left = 0, right = 0;
  for (size_t k = 1; k < n; ++k) {
    size_t length;
    if (k > right) {
      length = 0;
      while (length + k < n && reverse_at(s, length) == reverse_at(s, length + k)) ++length;
      if (length) { left = k; right = k + length - 1; }
    } else {
      size_t pair = k - left, remaining = right - k + 1;
      if (s->z[pair] < remaining) length = s->z[pair];
      else {
        size_t i = right + 1;
        while (i < n && reverse_at(s, i) == reverse_at(s, i - k)) ++i;
        length = i - k; left = k; right = i - 1;
      }
    }
    s->z[k] = (uint32_t)(length < limit ? length : limit);
    if (s->z[k] >= allowed) {
      uint32_t token = reverse_at(s, k - 1);
      /* Zero denotes no match, including allowed_length=0. The +1 retains
       * upstream's base penalty for a zero-length suffix in that mode. */
      uint32_t encoded = s->z[k] + 1;
      if (!s->lengths[token]) s->touched[s->touched_count++] = token;
      if (s->lengths[token] < encoded) s->lengths[token] = encoded;
    }
  }
}
float lie_dry_adjust(const lie_dry_state *s, uint32_t token, float logit) {
  if (!s || token >= s->vocab || !s->lengths[token] || s->single[token] || !isfinite(logit)) return logit;
  uint32_t exponent = s->lengths[token] - 1 - s->options.allowed_length;
  if (s->options.base > 1.000001f) {
    float bound = 88.7228391f / logf(s->options.base);
    if (bound < (float)exponent) exponent = (uint32_t)bound;
  }
  /* C++ pow(float, int) promotes to double at the pinned reference. */
  float penalty = (float)((double)s->options.multiplier *
                          pow((double)s->options.base, (double)exponent));
  return logit - penalty;
}
