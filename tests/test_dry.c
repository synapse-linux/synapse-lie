/* SPDX-License-Identifier: MIT */
#include "lie/dry.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Deliberately quadratic independent suffix oracle for small CPU fixtures. */
static float reference(const lie_dry_options *o, const uint32_t *input, size_t n,
                       const lie_dry_breaker *breakers, size_t nb,
                       uint32_t token, float logit) {
  if (!lie_dry_enabled(o)) return logit;
  if (n > o->penalty_last_n) { input += n - o->penalty_last_n; n = o->penalty_last_n; }
  if (n <= o->allowed_length) return logit;
  size_t limit = n;
  for (size_t end = n; end; --end) {
    size_t at = end - 1, longest = SIZE_MAX;
    for (size_t b = 0; b < nb; ++b) {
      const lie_dry_breaker *x = breakers + b;
      if (x->head != input[at] || x->tail_count > n - at - 1) continue;
      if (longest != SIZE_MAX && longest >= x->tail_count) continue;
      if (!memcmp(input + at + 1, x->tail, x->tail_count * sizeof(*input))) longest = x->tail_count;
    }
    if (longest != SIZE_MAX) { limit = n - at - 1 - longest; break; }
  }
  if (limit < o->allowed_length) return logit;
  for (size_t b = 0; b < nb; ++b)
    if (breakers[b].head == token && !breakers[b].tail_count) return logit;
  size_t longest = 0; int found = 0;
  for (size_t at = 0; at + 1 < n; ++at) {
    if (input[at + 1] != token) continue;
    size_t count = 0;
    while (count <= at && input[at - count] == input[n - 1 - count]) ++count;
    if (count > limit) count = limit;
    if (count >= o->allowed_length) { found = 1; if (count > longest) longest = count; }
  }
  if (!found) return logit;
  size_t exponent = longest - o->allowed_length;
  if (o->base > 1.000001f) {
    int max = (int)(88.7228391f / logf(o->base));
    if (exponent > (size_t)max) exponent = (size_t)max;
  }
  return logit - (float)((double)o->multiplier * pow((double)o->base, (double)exponent));
}
static void upstream_case(const uint32_t *ids, size_t count, size_t vocab,
                          float multiplier, uint32_t allowed,
                          const lie_dry_breaker *breakers, size_t nb,
                          const float *expected) {
  lie_dry_options o; lie_dry_options_init(&o);
  o.multiplier = multiplier; o.base = 1.1f; o.allowed_length = allowed; o.penalty_last_n = (uint32_t)count;
  lie_dry_state *s = NULL;
  assert(lie_dry_create(&o, (uint32_t)vocab, breakers, nb, 65536, &s) == LIE_DRY_OK);
  assert(lie_dry_accept(s, ids, count) == LIE_DRY_OK); lie_dry_prepare(s);
  float adjusted[8]; double sum = 0;
  for (size_t i = 0; i < vocab; ++i) { adjusted[i] = lie_dry_adjust(s, (uint32_t)i, 0); sum += exp(adjusted[i]); }
  for (size_t i = 0; i < vocab; ++i) assert(fabs(exp(adjusted[i]) / sum - expected[i]) < 0.000002);
  lie_dry_destroy(s);
}
static void upstream_cases(void) {
  const uint32_t a[] = {0,1}, b[] = {0,1,2,0,1}, c[] = {0,1,3,4,0,1}, d[] = {0,1,2,3,4,0,1};
  const float ea[] = {.25f,.25f,.25f,.25f}, eb[] = {.296923f,.296923f,.109232f,.296923f};
  const float ec[] = {.2f,.2f,.2f,.2f,.2f}, ed[] = {.241818f,.241818f,.032727f,.241818f,.241818f};
  const lie_dry_breaker breaker = {.head=3};
  upstream_case(a,2,4,1,2,NULL,0,ea); upstream_case(b,5,4,1,2,NULL,0,eb);
  upstream_case(c,6,5,1,2,&breaker,1,ec); upstream_case(b,5,5,2,2,NULL,0,ed);
  upstream_case(d,7,5,1,4,NULL,0,ec);
}
static uint32_t next(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s >> 16; }
static void oracle_and_lifecycle(void) {
  uint32_t seed = 7619;
  for (unsigned trial = 0; trial < 400; ++trial) {
    lie_dry_options o; lie_dry_options_init(&o);
    o.multiplier = .8f; o.penalty_last_n = 1 + next(&seed) % 96;
    o.allowed_length = next(&seed) % 6;
    lie_dry_breaker breakers[] = {{.head=5}, {.head=2,.tail_count=2,.tail={3,4}}, {.head=2,.tail_count=1,.tail={3}}};
    size_t nb = trial % 4;
    lie_dry_state *s = NULL;
    assert(lie_dry_create(&o, 8, breakers, nb, 65536, &s) == LIE_DRY_OK);
    uint32_t history[192]; size_t n = next(&seed) % 96;
    for (size_t i = 0; i < n; ++i) history[i] = next(&seed) % 8;
    assert(lie_dry_reset(s, history, n) == LIE_DRY_OK);
    for (unsigned turn = 0; turn < 80; ++turn) {
      uint32_t id = next(&seed) % 8;
      history[n++] = id; assert(lie_dry_accept(s, &id, 1) == LIE_DRY_OK);
      lie_dry_prepare(s); lie_dry_prepare(s);
      for (uint32_t token = 0; token < 8; ++token) {
        float expected = reference(&o, history, n, breakers, nb, token, (float)token - 3.5f);
        float actual = lie_dry_adjust(s, token, (float)token - 3.5f);
        assert(actual == expected);
      }
    }
    lie_dry_state *copy = NULL;
    assert(lie_dry_clone(s, &copy) == LIE_DRY_OK);
    lie_dry_prepare(copy);
    for (uint32_t i = 0; i < 8; ++i) assert(lie_dry_adjust(s,i,1)==lie_dry_adjust(copy,i,1));
    uint32_t bad[] = {2,8};
    assert(lie_dry_reset(s,bad,2)==LIE_DRY_INVALID && lie_dry_accept(s,bad,2)==LIE_DRY_INVALID);
    for (uint32_t i = 0; i < 8; ++i) assert(lie_dry_adjust(s,i,1)==lie_dry_adjust(copy,i,1));
    assert(lie_dry_reset(copy,NULL,0)==LIE_DRY_OK);lie_dry_prepare(copy);
    for (uint32_t i = 0; i < 8; ++i) assert(lie_dry_adjust(copy,i,1)==1);
    lie_dry_destroy(copy);lie_dry_destroy(s);
  }
}
static void boundaries_and_real_periods(void) {
  lie_dry_options o; lie_dry_options_init(&o);lie_dry_state *s=(void *)1;
  assert(lie_dry_create(&o,256,NULL,0,0,&s)==LIE_DRY_OK && !s);
  assert(lie_dry_adjust(s,0,4)==4 && lie_dry_bytes(s)==0);
  o.multiplier=1;
  assert(lie_dry_create(&o,256,NULL,0,1,&s)==LIE_DRY_RESOURCE && !s);
  lie_dry_options bad=o;bad.base=NAN;assert(!lie_dry_options_valid(&bad));
  bad=o;bad.multiplier=-1;assert(!lie_dry_options_valid(&bad));
  for (uint32_t period=69;period<=174;period+=105) {
    uint32_t ids[522];size_t n=period*3;
    for(size_t i=0;i<n;++i)ids[i]=(uint32_t)i%period;
    o.penalty_last_n=4096;o.allowed_length=128;
    assert(lie_dry_create(&o,256,NULL,0,65536,&s)==LIE_DRY_OK);
    assert(lie_dry_reset(s,ids,n)==LIE_DRY_OK);lie_dry_prepare(s);
    assert(lie_dry_adjust(s,0,4)<0);
    assert(lie_dry_adjust(s,255,0)==0);
    assert(lie_dry_adjust(s,0,-INFINITY)==-INFINITY);
    lie_dry_destroy(s);
  }
}
static void diagnostic_history_view(void) {
  lie_dry_history_view empty=lie_dry_history(NULL);
  assert(!empty.spans[0]&&!empty.spans[1]&&!empty.counts[0]&&!empty.counts[1]);
  lie_dry_options o;lie_dry_options_init(&o);o.multiplier=1;o.penalty_last_n=4;
  lie_dry_state *s=NULL,*copy=NULL;
  assert(lie_dry_create(&o,8,NULL,0,65536,&s)==LIE_DRY_OK);
  uint32_t first[]={1,2},more[]={3,4,5},expected[]={2,3,4,5};
  assert(lie_dry_reset(s,first,2)==LIE_DRY_OK);
  lie_dry_history_view view=lie_dry_history(s);
  assert(view.counts[0]==2&&!view.counts[1]&&!memcmp(view.spans[0],first,sizeof(first)));
  assert(lie_dry_accept(s,more,3)==LIE_DRY_OK);lie_dry_prepare(s);
  float before[8];for(unsigned i=0;i<8;++i)before[i]=lie_dry_adjust(s,i,1);
  view=lie_dry_history(s);assert(view.counts[0]==3&&view.counts[1]==1);
  assert(!memcmp(view.spans[0],expected,3*sizeof(uint32_t))&&view.spans[1][0]==5);
  for(unsigned i=0;i<8;++i)assert(before[i]==lie_dry_adjust(s,i,1));
  assert(lie_dry_clone(s,&copy)==LIE_DRY_OK);
  lie_dry_history_view clone=lie_dry_history(copy);
  assert(clone.spans[0]!=view.spans[0]&&clone.spans[1]!=view.spans[1]);
  assert(!memcmp(clone.spans[0],view.spans[0],3*sizeof(uint32_t))&&clone.spans[1][0]==5);
  assert(lie_dry_reset(s,NULL,0)==LIE_DRY_OK);view=lie_dry_history(s);
  assert(!view.counts[0]&&!view.counts[1]&&!view.spans[0]&&!view.spans[1]);
  lie_dry_destroy(copy);lie_dry_destroy(s);
}
int main(void) {
  upstream_cases();oracle_and_lifecycle();boundaries_and_real_periods();
  diagnostic_history_view();
  puts("C17 DRY: upstream cases, suffix oracle, windows and ownership; HOST-NOT-INFERENCE");
  return 0;
}
