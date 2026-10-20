/* SPDX-License-Identifier: MIT */
/* Mathematical/ownership fixtures; no model forward, weights or GPU. */
#include "lie/sampling.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int grow(void *ctx, size_t n, lie_sampling_probability **p, size_t *cap) {
  size_t limit = *(size_t *)ctx;
  if (n > limit) return 1;
  void *next = realloc(*p, n*sizeof(**p));
  if (!next) return 1;
  *p = next; *cap = n; return 0;
}
/* Independent scalar reference: intentionally scans unsorted history for each
 * token. Check cursor gaps/block boundaries, boosts, masks and ID tie-breaking. */
static void sparse_scan(void) {
  enum {N=1025};float logits[N],bias[N];uint8_t mask[N];
  lie_sampling_penalty penalties[]={{0,1,1},{63,2,1},{64,3,1},{129,5,1},{900,7,1},{4096,1,1}};
  size_t limit=N,count=0;lie_sampling_workspace w={.grow=grow,.context=&limit};
  lie_sampling_options o;lie_sampling_options_init(&o);
  o.repeat_penalty=1.5f;o.frequency_penalty=-.5f;o.presence_penalty=-.25f;
  for(unsigned shape=0;shape<4;++shape)for(unsigned masked=0;masked<2;++masked)
    for(unsigned biased=0;biased<2;++biased){
      for(size_t i=0;i<N;++i){
        logits[i]=shape==0?0:shape==1?(float)(i%13)-8:shape==2?-(float)i:(float)(N-i)/128;
        bias[i]=(float)(i%5)/8;mask[i]=(uint8_t)(i%3==1);
      }
      logits[127]=NAN;logits[128]=INFINITY;logits[192]=-INFINITY;
      lie_sampling_row r={.logits=logits,.count=N,.penalties=penalties,.penalty_count=6,
        .bias=biased?bias:NULL,.bias_count=biased?N:0,.allowed=masked?mask:NULL,.allowed_count=masked?N:0};
      double best=-INFINITY;uint32_t expected=UINT32_MAX;
      for(size_t i=0;i<N;++i){
        if((masked&&!mask[i])||!isfinite(logits[i]))continue;
        double value=logits[i];
        for(size_t k=0;k<6;++k)if(penalties[k].token==i){
          value=value<=0?value*o.repeat_penalty:value/o.repeat_penalty;
          value-=(double)o.frequency_penalty*penalties[k].generated_count;
          if(penalties[k].generated_count)value-=o.presence_penalty;
        }
        value+=biased?bias[i]:0;
        if(value>best){best=value;expected=(uint32_t)i;}
      }
      uint32_t actual=UINT32_MAX;
      assert(lie_sampling_greedy(&r,&o,&actual)==LIE_SAMPLING_OK&&actual==expected);
      o.temperature=1;o.top_k=1;
      assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK&&count==1&&w.entries[0].token==expected);
      o.temperature=0;
    }
  free(w.entries);
}
static void draw_state(void) {
  lie_sampling_draw_state state, copy;
  uint32_t token = 99;
  lie_sampling_draw_init(&state, UINT64_C(0x12345678));
  assert(state.rng == UINT64_C(0x12345678));
  assert(!lie_sampling_draw_peek(&state, &token) && token == 99);
  assert(lie_sampling_draw_defer(&state, 0));
  assert(!lie_sampling_draw_defer(&state, 7));
  assert(lie_sampling_draw_peek(&state, &token) && token == 0);
  lie_sampling_draw_copy(&copy, &state);
  lie_sampling_draw_clear_pending(&state);
  assert(!lie_sampling_draw_peek(&state, &token));
  assert(lie_sampling_draw_peek(&copy, &token) && token == 0);
  lie_sampling_draw_set_rng(&copy, 37);
  assert(copy.rng == 37 && !lie_sampling_draw_peek(&copy, &token));
  lie_sampling_draw_copy(&state, &state);
  assert(state.rng == UINT64_C(0x12345678));
}
static void policy_controls(void) {
  lie_sampling_policy p;
  lie_sampling_policy_init(&p);
  assert(p.seed == -1 && p.repeat_last_n == 64);
  assert(lie_sampling_policy_validate(&p) == LIE_SAMPLING_POLICY_OK);
  assert(lie_sampling_policy_unmodified_argmax(&p, false, false, false));
  assert(!lie_sampling_policy_unmodified_argmax(&p, true, false, false));
  p.temperature = 0.8f;
  p.top_k = 1;
  assert(!lie_sampling_policy_uses_random(&p));
  p.min_keep = 2;
  assert(lie_sampling_policy_uses_random(&p));
  p.top_p = 0;
  assert(lie_sampling_policy_validate(&p) == LIE_SAMPLING_POLICY_OK);
  p.seed = -2;
  assert(lie_sampling_policy_validate(&p) == LIE_SAMPLING_POLICY_SEED);
  p.seed = 0;
  p.repeat_penalty = 1.2f;
  assert(lie_sampling_policy_penalties_enabled(&p, false, false));
  assert(!lie_sampling_policy_unmodified_argmax(&p, false, false, false));
  p.temperature=0;p.top_k=0;p.min_keep=0;
  assert(lie_sampling_policy_verification_argmax(&p,false,false,false));
  assert(!lie_sampling_policy_verification_argmax(&p,true,false,false));
  assert(!lie_sampling_policy_verification_argmax(&p,false,true,false));
  assert(!lie_sampling_policy_verification_argmax(&p,false,false,true));
  p.temperature=0.01f;
  assert(!lie_sampling_policy_verification_argmax(&p,false,false,false));
  p.temperature=0;p.repeat_penalty=0;
  assert(!lie_sampling_policy_verification_argmax(&p,false,false,false));
}
int main(void) {
  draw_state();
  policy_controls();
  sparse_scan();
  lie_sampling_options o; lie_sampling_options_init(&o);
  float logits[] = {0, 1, 1, NAN, INFINITY, -INFINITY};
  lie_sampling_row r = {.logits=logits,.count=6};
  uint32_t token = 99;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_OK && token==1);
  uint8_t mask[] = {1,0,1,1,1,1};
  r.allowed=mask;r.allowed_count=6;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_OK && token==2);
  memset(mask,0,sizeof(mask));token=99;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_NO_FINITE && token==99);
  r.allowed=NULL;r.allowed_count=0;
  lie_sampling_penalty penalties[] = {{1,2,1},{2,1,1}};
  r.penalties=penalties;r.penalty_count=2;
  o.repeat_penalty=2;o.frequency_penalty=.5f;o.presence_penalty=.25f;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_OK && token==0);
  float bias[] = {0,0,1};r.bias=bias;r.bias_count=3;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_OK && token==2);
  assert(lie_sampling_penalize(-2,2,.5f,.25f,1,2)==-5.25);
  size_t limit=8192,count=99;
  lie_sampling_workspace w={.grow=grow,.context=&limit};
  r.penalties=NULL;r.penalty_count=0;r.bias=NULL;r.bias_count=0;
  lie_sampling_options_init(&o);o.temperature=1;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==3);
  double denom=1+2*exp(1);
  assert(w.entries[0].token==0 && fabs(w.entries[0].value-1/denom)<1e-15);
  assert(w.entries[1].token==1 && w.entries[1].value==w.entries[2].value);
  o.top_k=2;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==2);
  assert(w.entries[0].token==1 && w.entries[1].token==2 && w.entries[0].value==.5);
  o.top_p=.4f;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==1);
  o.min_keep=2;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==2);
  o.top_p=0;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==2);
  assert(w.entries[0].token==1 && w.entries[1].token==2 && w.entries[0].value==.5);
  o.min_keep=0;o.top_k=0;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==1);
  assert(w.entries[0].token==1 && w.entries[0].value==1);
  o.top_p=-FLT_MIN;
  assert(lie_sampling_options_validate(&o)==LIE_SAMPLING_INVALID);
  lie_sampling_options_init(&o);o.temperature=.25f;o.min_p=.9f;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==2);
  assert(w.entries[0].token==1 && w.entries[1].token==2);
  float *large=calloc(4097,sizeof(*large));assert(large);
  r=(lie_sampling_row){.logits=large,.count=4097};
  lie_sampling_options_init(&o);o.temperature=1;o.top_p=.75f;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==3073);
  for(size_t i=0;i<count;++i)assert(w.entries[i].token==i);
  o.top_p=0;o.min_keep=3;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==3);
  for(size_t i=0;i<count;++i)assert(w.entries[i].token==i && w.entries[i].value==1.0/3);
  o.min_keep=0;
  for(size_t i=0;i<4097;++i)large[i]=(float)i;
  o.top_k=7;o.top_p=1;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==7);
  for(size_t i=0;i<count;++i)assert(w.entries[i].token==4096-i);
  o.top_k=0;o.top_p=.999f;o.min_p=1;o.min_keep=5;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==5);
  free(large);free(w.entries);w=(lie_sampling_workspace){.grow=grow,.context=&limit};
  limit=1;r=(lie_sampling_row){.logits=logits,.count=6};count=99;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_RESOURCE && !count);
  free(w.entries);w=(lie_sampling_workspace){0};o.temperature=0;
  lie_sampling_probability single;
  w.entries=&single;w.capacity=1;
  assert(lie_sampling_build(&r,&o,&w,&count)==LIE_SAMPLING_OK && count==1);
  uint64_t seed=77, saved=seed;
  assert(lie_sampling_draw(w.entries,count,&seed,&token)==LIE_SAMPLING_OK && seed==saved);
  lie_sampling_probability probabilities[]={{10,.25},{20,.75}};
  unsigned totals[2]={0};seed=77;
  for(unsigned i=0;i<100000;++i){
    assert(lie_sampling_draw(probabilities,2,&seed,&token)==LIE_SAMPLING_OK);
    assert(token==10||token==20);++totals[token==20];
  }
  assert(totals[0]>24000 && totals[0]<26000);
  seed=0;uint64_t first=lie_sampling_next_random(&seed);
  assert(first==UINT64_C(973819730272012410));
  assert(seed==UINT64_C(285734347287933762));
  probabilities[0].value=NAN;saved=seed;token=99;
  assert(lie_sampling_draw(probabilities,2,&seed,&token)==LIE_SAMPLING_INVALID);
  assert(seed==saved && token==99);
  penalties[1].token=1;r.penalties=penalties;r.penalty_count=2;
  assert(lie_sampling_greedy(&r,&o,&token)==LIE_SAMPLING_INVALID);
  r.penalties=NULL;r.penalty_count=0;o.top_p=NAN;
  assert(lie_sampling_options_validate(&o)==LIE_SAMPLING_INVALID);
  o.top_p=1;o.struct_bytes=0;
  assert(lie_sampling_options_validate(&o)==LIE_SAMPLING_INVALID);
  puts("C17_DENSE_SAMPLING_CONTRACT_PASS_NOT_INFERENCE");
}
