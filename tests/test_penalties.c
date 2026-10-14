/* SPDX-License-Identifier: MIT */
#include "lie/penalties.h"
#include "lie/sampling.h"
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static void options(void) {
  lie_penalty_options empty={0}, resolved, defaults={0};double f=0,p=0;
  assert(lie_penalty_options_resolve(NULL,&empty,&resolved));
  assert(resolved.repeat_penalty==1 && resolved.repeat_last_n==64 &&
         resolved.dry.base==1.75f && resolved.dry.allowed_length==2 &&
         resolved.dry.penalty_last_n==64 && !resolved.dry.multiplier &&
         resolved.breaker_count==4 && !strcmp(resolved.breakers[0],"\n"));
  assert(lie_penalty_cli(&defaults,&f,&p,"--dry-multiplier","0.8")==1);
  assert(lie_penalty_cli(&defaults,&f,&p,"--repeat-last-n","128")==1);
  assert(lie_penalty_cli(&defaults,&f,&p,"--dry-sequence-breaker","END")==1);
  assert(defaults.breaker_count==1 && !strcmp(defaults.breakers[0],"END"));
  assert(lie_penalty_cli(&defaults,&f,&p,"--dry-sequence-breaker","STOP")==1);
  assert(defaults.breaker_count==2);
  assert(lie_penalty_options_resolve(&defaults,&empty,&resolved));
  assert(resolved.dry.multiplier==.8f && resolved.repeat_last_n==128 && resolved.breaker_count==2);
  lie_penalty_options request={0};
  assert(lie_penalty_cli(&request,&f,&p,"--dry-multiplier","0")==1);
  assert(lie_penalty_cli(&request,&f,&p,"--dry-sequence-breaker","none")==1);
  assert(lie_penalty_options_resolve(&defaults,&request,&resolved));
  assert(!resolved.dry.multiplier && !resolved.breaker_count && resolved.repeat_last_n==128);
  assert(lie_penalty_cli(&request,&f,&p,"--dry-sequence-breaker","A")==1);
  assert(request.breaker_count==1 && !strcmp(request.breakers[0],"A"));
  const char *flags[]={"--repeat-penalty","--repeat-penalty","--repeat-penalty",
    "--repeat-last-n","--dry-penalty-last-n","--dry-base","--dry-multiplier",
    "--dry-allowed-length","--dry-penalty-last-n","--dry-sequence-breaker"};
  const char *values[]={"0","nan","1e-50","-1","-1","0.9","-1","2.0","1048577",""};
  for(size_t i=0;i<sizeof(flags)/sizeof(*flags);++i) {
    lie_penalty_options before=request;
    assert(lie_penalty_cli(&request,&f,&p,flags[i],values[i])==-1);
    assert(!memcmp(&before,&request,sizeof(before)));
  }
  assert(lie_penalty_cli(&request,&f,&p,"--dry-penalty-last-n","1048576")==1);
  assert(lie_penalty_cli(&request,&f,&p,"--frequency-penalty","0")==1);
  assert(request.set&LIE_PENALTY_FREQUENCY);
  assert(lie_penalty_cli(&request,&f,&p,"--presence-penalty","1.5")==1 && p==1.5);
  assert(lie_penalty_cli(&request,&f,&p,"--invented-option","1")==0);
  request.set|=1u<<31;assert(!lie_penalty_options_valid(&request));
}
static int piece(void *ctx,uint32_t id,const char **bytes,size_t *n) {
  (void)ctx;static const char *words[]={"xxabczz","xxab","bc","c","a","b"};
  *bytes=words[id];*n=strlen(*bytes);return 0;
}
static int tail(void *ctx,const char *s,size_t n,uint32_t *ids,size_t cap,size_t *used) {
  assert(cap==LIE_DRY_BREAKER_TAIL_MAX);
  if (ctx) {ids[0]=99;*used=1;return 0;}
  if(n==1 && s[0]=='c') {ids[0]=3;*used=1;return 0;}
  if(n==2 && !memcmp(s,"bc",2)) {ids[0]=2;*used=1;return 0;}
  return 1;
}
static void breakers(void) {
  const char *strings[]={"abc","bc"};lie_dry_breaker *b=NULL;size_t n=0;
  assert(lie_dry_compile_breakers(6,strings,2,piece,tail,NULL,65536,&b,&n)==LIE_DRY_OK);
  assert(n==5 && b[0].head==0 && !b[0].tail_count);
  assert(b[1].head==1 && b[1].tail_count==1 && b[1].tail[0]==3);
  assert(b[2].head==2 && !b[2].tail_count);
  assert(b[3].head==4 && b[3].tail[0]==2);
  assert(b[4].head==5 && b[4].tail[0]==3);
  lie_dry_breakers_free(b);
  assert(lie_dry_compile_breakers(6,strings,2,piece,tail,NULL,1,&b,&n)==LIE_DRY_RESOURCE && !b && !n);
  assert(lie_dry_compile_breakers(6,strings,2,piece,tail,(void *)1,65536,&b,&n)==LIE_DRY_INVALID && !b && !n);
}
static void overflow_excludes(void) {
  lie_dry_options d;lie_dry_options_init(&d);d.multiplier=FLT_MAX;d.base=2;
  lie_dry_state *state=NULL;
  assert(lie_dry_create(&d,3,NULL,0,65536,&state)==LIE_DRY_OK);
  uint32_t ids[40]={0};assert(lie_dry_reset(state,ids,40)==LIE_DRY_OK);
  const float logits[]={5,2,1};lie_sampling_row r={.logits=logits,.count=3,.dry=state};
  lie_sampling_options o;lie_sampling_options_init(&o);uint32_t chosen=99;
  assert(lie_sampling_greedy(&r,&o,&chosen)==LIE_SAMPLING_OK && chosen==1);
  assert(lie_dry_adjust(state,0,5)==-INFINITY);
  lie_sampling_probability entries[3];lie_sampling_workspace w={.entries=entries,.capacity=3};size_t n=0;
  o.temperature=1;assert(lie_sampling_build(&r,&o,&w,&n)==LIE_SAMPLING_OK && n==2);
  assert(entries[0].token==1 && entries[1].token==2);
  lie_dry_destroy(state);
}
int main(void) {
  options();breakers();overflow_excludes();
  puts("Penalty CLI/defaults/overrides/breaker compilation and overflow: HOST-NOT-INFERENCE");
}
