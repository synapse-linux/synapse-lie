/* SPDX-License-Identifier: MIT */
/* HOST conditional-law fixtures only. No model/GPU or production policy. */
#define _POSIX_C_SOURCE 200809L
#include "sampling_trace_replay.h"
#include "lie/sampling_trace.h"
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static lie_sampling_scope_controls controls(void) {
  lie_sampling_scope_controls c={.abi_version=LIE_SAMPLING_SCOPE_ABI,.struct_bytes=sizeof(c)};
  lie_sampling_policy_init(&c.policy);c.policy.temperature=1;c.policy.seed=1;c.policy.min_keep=1;
  return c;
}
static lie_sampling_observation observation(const float *row,size_t count) {
  return (lie_sampling_observation){.abi_version=LIE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(lie_sampling_observation),.kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,
    .token=1,.rng_before=1,.rng_after=33554433,.logits=row,.logit_count=count};
}
static void unit(void) {
  float row[]={0,0,0,0,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
  lie_sampling_scope_controls c=controls();lie_sampling_observation d=observation(row,8);
  lie_trace_replay_result r={0};
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK);
  assert(r.token==1&&r.rng==33554433&&r.support_count==4&&r.selected_probability==.25);
  lie_trace_replay_result saved=r;
  ++d.token;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_TOKEN);
  assert(!memcmp(&r,&saved,sizeof(r)));--d.token;
  ++d.rng_after;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_RNG);--d.rng_after;
  d.abi_version++;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);d.abi_version--;
  assert(lie_trace_replay_decision(1048577,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);
  assert(lie_trace_replay_decision(8,NULL,&c,&r)==LIE_TRACE_REPLAY_INVALID);
  assert(lie_trace_replay_decision(8,&d,&c,NULL)==LIE_TRACE_REPLAY_INVALID);
  c.policy.temperature=NAN;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);c.policy.temperature=1;

  uint32_t mapping[]={7,3,5,1};float compact[]={0,0,0,0};float masses[]={.25,.25,.25,.25};
  d=observation(compact,4);d.kind=LIE_SAMPLING_OBSERVE_PROPOSAL;d.token=3;
  d.logit_ids=mapping;d.proposal_ids=mapping;d.proposal_probabilities=masses;
  d.proposal_count=4;d.proposal_token=3;d.proposal_probability=.25;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK);
  assert(r.token==3&&r.rng==33554433&&r.selected_probability==.25);
  masses[0]=.5;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_PROPOSAL);masses[0]=.25;
  d.proposal_probability=.5;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_PROPOSAL);d.proposal_probability=.25;
  mapping[0]=8;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);mapping[0]=7;

  float target[]={-INFINITY,0,-INFINITY,0,-INFINITY,0,-INFINITY,0};
  d.logits=target;d.logit_count=8;d.logit_ids=NULL;d.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;
  d.accepted=1;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.accepted);
  d.accepted=0;assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_ACCEPTANCE);
  uint32_t id=3;float mass=1;
  for(size_t i=0;i<8;++i)target[i]=i==5?0:-INFINITY;
  d.proposal_ids=&id;d.proposal_probabilities=&mass;d.proposal_count=1;
  d.proposal_probability=1;d.proposal_token=3;d.token=5;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&!r.accepted&&r.token==5);
  /* The acceptance draw advances RNG; the singleton residual consumes none. */
  assert(r.rng==33554433&&r.selected_probability==1);

  d=observation(row,8);d.deferred=1;d.token=5;d.rng_after=d.rng_before;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_DEFERRED);
  uint8_t mask[]={1,1,1,1,1,0,1,1};d.allowed=mask;d.allowed_count=8;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);

  /* DRY ring is independent of disabled ordinary penalty history. */
  float repeated[]={-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,2,1,-INFINITY};
  uint32_t history[]={5,5,5,5};lie_dry_options dry;
  uint32_t before[4];memcpy(before,history,sizeof(before));
  lie_dry_options_init(&dry);dry.multiplier=1;
  c=controls();c.policy.temperature=0;c.dry=&dry;
  c.dry_history.spans[0]=history;c.dry_history.counts[0]=4;
  d=observation(repeated,8);d.token=6;d.rng_after=d.rng_before;
  assert(!d.history_count&&!d.penalty_count);
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.token==6);
  c.dry_history.counts[0]=2;c.dry_history.spans[1]=history+2;c.dry_history.counts[1]=2;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.token==6);
  c.dry_history.spans[1]=NULL;c.dry_history.counts[1]=0;c.dry_history.counts[0]=4;
  lie_dry_breaker breaker={.head=5};c.breakers=&breaker;c.breaker_count=1;d.token=5;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.token==5);
  c.breakers=NULL;c.breaker_count=0;c.dry=NULL;c.dry_history.counts[0]=0;
  float bias[]={0,0,0,0,0,0,2,0};c.logit_bias=bias;c.logit_bias_count=8;d.token=6;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.token==6);
  uint8_t exclude[]={1,1,1,1,1,1,0,1};d.allowed=exclude;d.allowed_count=8;d.token=5;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_OK&&r.token==5);
  --d.allowed_count;
  assert(lie_trace_replay_decision(8,&d,&c,&r)==LIE_TRACE_REPLAY_INVALID);
  assert(!memcmp(before,history,sizeof(before)));
  size_t layout[15]={0};assert(lie_trace_replay_layout(layout,15)==15);
  assert(layout[0]==sizeof(d)&&layout[1]==sizeof(c)&&layout[7]==sizeof(r));
}

static uint64_t delivered;
static void send(lie_core_sampling_observer *o,lie_core_sampling_event *e) {
  o->observe(o->context,e);++delivered;
}
static void fixture(int root,const char *name,unsigned mode) {
  assert(!mkdirat(root,name,0700));
  int dir=openat(root,name,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);assert(dir>=0);
  lie_sampling_trace_options options;lie_sampling_trace_options_init(&options);
  options.max_bytes=65536;options.max_events=32;options.max_record_bytes=8192;
  if(mode==3)options.max_events=2;
  lie_sampling_trace *trace=NULL;lie_error error={{0}};
  assert(lie_sampling_trace_openat(dir,&options,&trace,&error)==LIE_OK);
  lie_core_sampling_observer observer;assert(lie_sampling_trace_observer(trace,&observer,&error)==LIE_OK);
  lie_core_sampling_event e={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(e),
    .kind=LIE_CORE_SAMPLING_BEGIN,.job_id=41,.output_identity="fixture-live",
    .position_before=19,.reserved_tokens=2,.reasoning_before=true,.status=LIE_OK};
  if(mode==4||mode==6||mode==7)e.reserved_tokens=3;
  if(mode==5)e.position_before=3;
  lie_sampling_scope_controls c=controls();
  lie_dry_options dry;lie_dry_options_init(&dry);dry.multiplier=1;
  uint32_t history[]={7,6,5,1,1};
  if(mode==5){c.dry=&dry;c.dry_history.spans[0]=history;c.dry_history.counts[0]=3;}
  float head[]={0,0,0,0,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
  lie_sampling_observation d=observation(head,8);delivered=0;
  send(&observer,&e);
  e.kind=LIE_CORE_SAMPLING_DECISION;e.decision=&d;e.controls=&c;
  if(mode==2) {
    d.deferred=1;d.token=5;d.rng_before=d.rng_after=3659449627584515;
    send(&observer,&e);
  } else {
    send(&observer,&e);
    uint32_t mapping[]={7,3,5,1};float compact[]={0,0,0,0},mass[]={.25,.25,.25,.25};
    d=observation(compact,4);d.kind=LIE_SAMPLING_OBSERVE_PROPOSAL;
    d.logit_ids=mapping;d.proposal_ids=mapping;d.proposal_probabilities=mass;d.proposal_count=4;
    d.token=d.proposal_token=1;d.proposal_probability=.25;
    /* The controller advances root RNG once for a mixed draft seed. */
    d.rng_before=UINT64_C(12380297144915551517);d.rng_after=UINT64_C(1067622037958815864);
    if(mode==5)c.dry_history.counts[0]=4;
    if(mode==1) {
      d.logit_count=d.proposal_count=1;mapping[0]=3;mass[0]=1;
      d.token=d.proposal_token=3;d.proposal_probability=1;
    }
    send(&observer,&e);
    if(mode==4) {
      d.rng_before=UINT64_C(1067622037958815864);d.rng_after=UINT64_C(4381723863041297023);
      send(&observer,&e);
    }
    float target[]={-INFINITY,0,-INFINITY,0,-INFINITY,0,-INFINITY,0};
    if(mode==1)for(size_t i=0;i<8;++i)target[i]=i==5?0:-INFINITY;
    d.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;d.logits=target;d.logit_count=8;d.logit_ids=NULL;
    d.accepted=mode!=1;d.token=mode==1?5:1;
    d.rng_before=1126174793148417;d.rng_after=3659449627584515;
    send(&observer,&e);
    if(mode==4) {
      d.rng_before=3659449627584515;d.rng_after=UINT64_C(2306758490171379329);
      send(&observer,&e);
    }
    if(mode==6||mode==7) {
      uint32_t copied_id=1;float copied_mass=1;
      if(mode==6) {
        for(size_t i=0;i<8;++i)target[i]=i==1?0:-INFINITY;
        d.proposal_ids=&copied_id;d.proposal_probabilities=&copied_mass;
        d.proposal_count=1;d.proposal_probability=1;
      }
      d.rng_before=3659449627584515;d.rng_after=UINT64_C(2306758490171379329);
      send(&observer,&e);
    }
  }
  lie_mtp_outcome out={.status=LIE_OK,.tokens={1,1},.emitted=2,.position=21,.drafted=1,.accepted=1};
  if(mode==1){out.emitted=1;out.position=20;out.accepted=0;}
  if(mode==2){out.tokens[0]=5;out.emitted=1;out.position=20;out.drafted=out.accepted=0;}
  if(mode==4||mode==6||mode==7){out.tokens[2]=1;out.emitted=3;out.position=22;out.drafted=out.accepted=2;}
  if(mode==5)out.position=5;
  e.kind=LIE_CORE_SAMPLING_END;e.decision=NULL;e.controls=NULL;e.outcome=&out;send(&observer,&e);
  if(mode==1) {
    e.position_before=20;e.reserved_tokens=1;e.kind=LIE_CORE_SAMPLING_BEGIN;e.outcome=NULL;
    send(&observer,&e);
    d=observation(head,8);d.deferred=1;d.token=5;d.rng_before=d.rng_after=3659449627584515;
    e.kind=LIE_CORE_SAMPLING_DECISION;e.decision=&d;e.controls=&c;send(&observer,&e);
    out=(lie_mtp_outcome){.status=LIE_OK,.tokens={5},.emitted=1,.position=21};
    e.kind=LIE_CORE_SAMPLING_END;e.decision=NULL;e.controls=NULL;e.outcome=&out;send(&observer,&e);
  }
  if(mode==5) {
    c.dry_history.counts[0]=5;
    e.position_before=5;e.reserved_tokens=1;e.kind=LIE_CORE_SAMPLING_BEGIN;e.outcome=NULL;
    send(&observer,&e);
    float singleton[]={-INFINITY,-INFINITY,0,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    d=observation(singleton,8);d.token=2;d.rng_before=d.rng_after=3659449627584515;
    e.kind=LIE_CORE_SAMPLING_DECISION;e.decision=&d;e.controls=&c;send(&observer,&e);
    out=(lie_mtp_outcome){.status=LIE_OK,.tokens={2},.emitted=1,.position=6};
    e.kind=LIE_CORE_SAMPLING_END;e.decision=NULL;e.controls=NULL;e.outcome=&out;send(&observer,&e);
  }
  lie_core_sampling_info core={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(core),.revision=1,.delivered_events=delivered,.scopes=mode==1||mode==5?2:1,.enabled=1};
  lie_sampling_trace_info info;lie_sampling_trace_info_init(&info);
  assert(lie_sampling_trace_close(&trace,&core,&info,&error)==(mode==3?LIE_BACKEND_FAILED:LIE_OK));
  assert(!trace&&info.finished&&info.complete==(mode!=3));assert(!close(dir));
}
static void terminal_fixture(int root,const char *name,unsigned mode) {
  assert(mode<3&&!mkdirat(root,name,0700));
  int dir=openat(root,name,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);assert(dir>=0);
  lie_sampling_trace_options options;lie_sampling_trace_options_init(&options);
  options.max_bytes=65536;options.max_events=32;options.max_record_bytes=8192;
  lie_sampling_trace *trace=NULL;lie_error error={{0}};
  assert(lie_sampling_trace_openat(dir,&options,&trace,&error)==LIE_OK);
  lie_core_sampling_observer observer;assert(lie_sampling_trace_observer(trace,&observer,&error)==LIE_OK);
  lie_core_sampling_event e={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(e),
    .kind=LIE_CORE_SAMPLING_BEGIN,.job_id=41,.output_identity="fixture-terminal",
    .position_before=19,.reserved_tokens=2,.reasoning_before=true,.status=LIE_OK};
  lie_sampling_scope_controls c=controls();
  float head[]={0,0,0,0,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
  lie_sampling_observation d=observation(head,8);delivered=0;send(&observer,&e);
  e.kind=LIE_CORE_SAMPLING_DECISION;e.decision=&d;e.controls=&c;send(&observer,&e);
  if(mode) {
    uint32_t proposal=3;float logit=0,mass=1;
    d=observation(&logit,1);d.kind=LIE_SAMPLING_OBSERVE_PROPOSAL;
    d.logit_ids=d.proposal_ids=&proposal;d.proposal_probabilities=&mass;d.proposal_count=1;
    d.token=d.proposal_token=3;d.proposal_probability=1;
    d.rng_before=UINT64_C(12380297144915551517);d.rng_after=UINT64_C(1067622037958815864);
    send(&observer,&e);
    float target[8];
    for(size_t i=0;i<8;++i)target[i]=i==(mode==1?3u:5u)?0:-INFINITY;
    d.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;d.logits=target;d.logit_count=8;d.logit_ids=NULL;
    d.token=mode==1?3:5;d.accepted=mode==1;
    d.rng_before=1126174793148417;d.rng_after=3659449627584515;
    send(&observer,&e);
  }
  lie_mtp_outcome out={.status=LIE_OK,.tokens={1},.emitted=mode?1u:0u,
    .position=mode?20u:19u,.drafted=mode?1u:0u,.accepted=0,.stop=1};
  e.kind=LIE_CORE_SAMPLING_END;e.decision=NULL;e.controls=NULL;e.outcome=&out;send(&observer,&e);
  lie_core_sampling_info core={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(core),.revision=1,.delivered_events=delivered,.scopes=1,.enabled=1};
  lie_sampling_trace_info info;lie_sampling_trace_info_init(&info);
  assert(lie_sampling_trace_close(&trace,&core,&info,&error)==LIE_OK);
  assert(!trace&&info.finished&&info.complete);assert(!close(dir));
}
int main(int argc,char **argv) {
  unit();
  if(argc==2) {
    int root=open(argv[1],O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);assert(root>=0);
    fixture(root,"accepted",0);fixture(root,"rejected-deferred",1);
    fixture(root,"detached-deferred",2);fixture(root,"capped",3);
    fixture(root,"multiple-proposals",4);fixture(root,"dry-timeline",5);
    fixture(root,"cached-pointmass",6);fixture(root,"missing-draft",7);
    terminal_fixture(root,"terminal-head",0);terminal_fixture(root,"terminal-accepted",1);
    terminal_fixture(root,"terminal-residual",2);assert(!close(root));
  } else assert(argc==1);
  puts("Conditional trace replay controls: PASS (HOST-NOT-INFERENCE)");
}
