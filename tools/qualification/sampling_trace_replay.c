/* SPDX-License-Identifier: MIT */
/* Conditional decision replay only; no neural forward or policy replacement. */
#include "sampling_trace_replay.h"
#include "lie/sampling_distribution.h"
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { ARRAY_LIMIT=1048576, BREAKER_LIMIT=65536, PROPOSAL_LIMIT=64 };
_Static_assert(sizeof(float)==4&&FLT_RADIX==2&&FLT_MANT_DIG==24,
               "Replay requires IEEE binary32");
static bool span(const void *p,size_t n) {return n<=ARRAY_LIMIT&&(!n||p);}
static bool ids(const uint32_t *p,size_t n,size_t vocabulary) {
  if(!span(p,n))return false;
  for(size_t i=0;i<n;++i)if(p[i]>=vocabulary)return false;
  return true;
}
static lie_sampling_options options(const lie_sampling_policy *p) {
  lie_sampling_options o;lie_sampling_options_init(&o);
  o.temperature=p->temperature;o.top_k=p->top_k;o.top_p=p->top_p;
  o.min_p=p->min_p;o.min_keep=p->min_keep;o.repeat_penalty=p->repeat_penalty;
  o.frequency_penalty=p->frequency_penalty;o.presence_penalty=p->presence_penalty;
  return o;
}
static bool valid(size_t vocab,const lie_sampling_observation *d,
                  const lie_sampling_scope_controls *c) {
  if(!vocab||vocab>ARRAY_LIMIT||!d||!c||
     d->abi_version!=LIE_SAMPLING_OBSERVER_ABI||d->struct_bytes!=sizeof(*d)||
     c->abi_version!=LIE_SAMPLING_SCOPE_ABI||c->struct_bytes!=sizeof(*c)||
     d->kind<LIE_SAMPLING_OBSERVE_TARGET_DRAW||d->kind>LIE_SAMPLING_OBSERVE_VERIFICATION||
     d->accepted>1||d->deferred>1||d->token>=vocab||
     lie_sampling_policy_validate(&c->policy)!=LIE_SAMPLING_POLICY_OK||
     !d->logit_count||!span(d->logits,d->logit_count)||
     !ids(d->history,d->history_count,vocab)||
     !span(d->penalties,d->penalty_count)||
     !span(c->logit_bias,c->logit_bias_count)||
     (d->allowed?(d->allowed_count!=vocab):d->allowed_count!=0)||
     c->breaker_count>BREAKER_LIMIT||(c->breaker_count&&!c->breakers)||
     !ids(c->dry_history.spans[0],c->dry_history.counts[0],vocab)||
     !ids(c->dry_history.spans[1],c->dry_history.counts[1],vocab))return false;
  for(size_t i=0;i<d->penalty_count;++i)
    if(d->penalties[i].token>=vocab||
       (i&&d->penalties[i-1].token>=d->penalties[i].token))return false;
  if(c->dry) {
    if(!lie_dry_options_valid(c->dry)||c->dry->penalty_last_n>ARRAY_LIMIT||
       c->dry_history.counts[0]>c->dry->penalty_last_n||
       c->dry_history.counts[1]>c->dry->penalty_last_n-c->dry_history.counts[0])return false;
  } else if(c->breaker_count||c->dry_history.counts[0]||c->dry_history.counts[1])return false;
  if(d->kind==LIE_SAMPLING_OBSERVE_PROPOSAL) {
    if(d->logit_count>PROPOSAL_LIMIT||!d->logit_ids||
       !ids(d->logit_ids,d->logit_count,vocab)||d->accepted||d->deferred)return false;
  } else if(d->logit_ids||d->logit_count!=vocab)return false;
  if(d->kind!=LIE_SAMPLING_OBSERVE_TARGET_DRAW&&d->deferred)return false;
  if(d->kind==LIE_SAMPLING_OBSERVE_TARGET_DRAW) {
    if(d->accepted||d->proposal_count)return false;
  } else if(!d->proposal_count||d->proposal_count>PROPOSAL_LIMIT||
            !ids(d->proposal_ids,d->proposal_count,vocab)||
            !span(d->proposal_probabilities,d->proposal_count))return false;
  return true;
}

lie_trace_replay_status lie_trace_replay_decision(size_t vocab,
    const lie_sampling_observation *d,const lie_sampling_scope_controls *c,
    lie_trace_replay_result *result) {
  if(!result||!valid(vocab,d,c))return LIE_TRACE_REPLAY_INVALID;
  lie_trace_replay_result out={.rng=d->rng_before};
  if(d->deferred) {
    if(d->allowed&&!d->allowed[d->token])return LIE_TRACE_REPLAY_INVALID;
    if(d->rng_before!=d->rng_after)return LIE_TRACE_REPLAY_RNG;
    out.token=d->token;*result=out;return LIE_TRACE_REPLAY_DEFERRED;
  }
  lie_trace_replay_status status=LIE_TRACE_REPLAY_RESOURCE;
  lie_dry_state *dry=NULL;lie_sampling_probability *storage=NULL;
  float *masked=NULL;uint32_t *proposal_ids=NULL;float *proposal_mass=NULL;
  if(c->dry) {
    lie_dry_status rc=lie_dry_create(c->dry,(uint32_t)vocab,c->breakers,
        c->breaker_count,32u*1024u*1024u,&dry);
    if(rc!=LIE_DRY_OK){status=rc==LIE_DRY_RESOURCE?status:LIE_TRACE_REPLAY_INVALID;goto done;}
    for(size_t i=0;i<2;++i)
      if(lie_dry_accept(dry,c->dry_history.spans[i],c->dry_history.counts[i])!=LIE_DRY_OK){status=LIE_TRACE_REPLAY_INVALID;goto done;}
  }
  storage=calloc(vocab*4,sizeof(*storage));
  if(!storage)goto done;
  lie_sampling_workspace w={storage,vocab,NULL,NULL},scratch={storage+vocab,vocab,NULL,NULL},
      draft={storage+2*vocab,vocab,NULL,NULL},residual={storage+3*vocab,vocab,NULL,NULL};
  const lie_sampling_options o=options(&c->policy);
  lie_sampling_row row={d->logits,d->logit_count,d->penalties,d->penalty_count,
      c->logit_bias,c->logit_bias_count,d->allowed,d->allowed_count,dry};
  lie_sampling_status numerical=LIE_SAMPLING_OK;size_t count=0;
  if(d->kind==LIE_SAMPLING_OBSERVE_PROPOSAL) {
    const float *prepared=d->logits;
    if(d->allowed) {
      masked=malloc(d->logit_count*sizeof(*masked));if(!masked)goto done;
      for(size_t i=0;i<d->logit_count;++i)
        masked[i]=d->allowed[d->logit_ids[i]]?d->logits[i]:-INFINITY;
      prepared=masked;
    }
    lie_sampling_ranked_row ranked;lie_sampling_ranked_row_init(&ranked);
    ranked.logits=prepared;ranked.count=d->logit_count;
    ranked.token_ids=d->logit_ids;ranked.token_id_count=d->logit_count;
    ranked.penalties=d->penalties;ranked.penalty_count=d->penalty_count;ranked.dry=dry;
    /* This deliberately matches Distribution(compact): bias is not added by
     * that selected provider path. Target full-row bias remains independent. */
    numerical=lie_sampling_distribution_ranked(&ranked,&o,&w,&scratch,&count);
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    numerical=lie_sampling_distribution_stable(w.entries,&count,1.0);
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    proposal_ids=malloc(PROPOSAL_LIMIT*sizeof(*proposal_ids));
    proposal_mass=malloc(PROPOSAL_LIMIT*sizeof(*proposal_mass));
    if(!proposal_ids||!proposal_mass)goto done;
    lie_sampling_proposal proposal;lie_sampling_proposal_init(&proposal);
    proposal.ids=proposal_ids;proposal.probabilities=proposal_mass;proposal.capacity=PROPOSAL_LIMIT;
    numerical=lie_sampling_proposal_quantize(w.entries,count,d->logit_ids,d->logit_count,&out.rng,&proposal);
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    if(proposal.count!=d->proposal_count||proposal.token!=d->proposal_token||
       memcmp(&proposal.probability,&d->proposal_probability,sizeof(float))||
       memcmp(proposal.ids,d->proposal_ids,proposal.count*sizeof(*proposal.ids))||
       memcmp(proposal.probabilities,d->proposal_probabilities,proposal.count*sizeof(float))) {
      status=LIE_TRACE_REPLAY_PROPOSAL;goto done;
    }
    out.token=proposal.token;out.selected_probability=proposal.probability;
    out.support_count=proposal.count;
  } else if(d->kind==LIE_SAMPLING_OBSERVE_TARGET_DRAW&&o.temperature==0) {
    numerical=lie_sampling_greedy(&row,&o,&out.token);
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    out.selected_probability=1;out.support_count=1;
  } else {
    numerical=lie_sampling_build(&row,&o,&w,&count);
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    if(d->kind==LIE_SAMPLING_OBSERVE_TARGET_DRAW) {
      numerical=lie_sampling_draw(w.entries,count,&out.rng,&out.token);
    } else {
      /* Selected Distribution(full) wraps dense_build with FromOwned, which
       * performs stable normalization by1, without checked re-ranking. */
      numerical=lie_sampling_distribution_stable(w.entries,&count,1.0);
      if(numerical!=LIE_SAMPLING_OK)goto numeric;
      lie_sampling_proposal_view proposal;lie_sampling_proposal_view_init(&proposal);
      proposal.ids=d->proposal_ids;proposal.probabilities=d->proposal_probabilities;
      proposal.count=d->proposal_count;proposal.token=d->proposal_token;
      proposal.probability=d->proposal_probability;
      bool accepted=false;
      numerical=lie_sampling_proposal_verify(w.entries,count,vocab,&proposal,
          &draft,&residual,&out.rng,&out.token,&accepted);
      out.accepted=accepted;
    }
    if(numerical!=LIE_SAMPLING_OK)goto numeric;
    out.selected_probability=lie_sampling_distribution_probability(w.entries,count,out.token);
    out.support_count=count;
  }
  if(out.token!=d->token){status=LIE_TRACE_REPLAY_TOKEN;goto done;}
  if(out.rng!=d->rng_after){status=LIE_TRACE_REPLAY_RNG;goto done;}
  if(d->kind==LIE_SAMPLING_OBSERVE_VERIFICATION&&out.accepted!=d->accepted){status=LIE_TRACE_REPLAY_ACCEPTANCE;goto done;}
  *result=out;status=LIE_TRACE_REPLAY_OK;goto done;
numeric:
  status=numerical==LIE_SAMPLING_RESOURCE?LIE_TRACE_REPLAY_RESOURCE:LIE_TRACE_REPLAY_NUMERIC;
done:
  lie_dry_destroy(dry);free(storage);free(masked);free(proposal_ids);free(proposal_mass);
  return status;
}

size_t lie_trace_replay_layout(size_t *out,size_t capacity) {
  const size_t fields[]={sizeof(lie_sampling_observation),sizeof(lie_sampling_scope_controls),
    sizeof(lie_sampling_policy),sizeof(lie_sampling_penalty),sizeof(lie_dry_options),
    sizeof(lie_dry_breaker),sizeof(lie_dry_history_view),sizeof(lie_trace_replay_result),
    offsetof(lie_sampling_observation,rng_before),offsetof(lie_sampling_observation,logits),
    offsetof(lie_sampling_observation,proposal_probability),
    offsetof(lie_sampling_scope_controls,policy),offsetof(lie_sampling_scope_controls,dry_history),
    offsetof(lie_sampling_policy,seed),offsetof(lie_sampling_policy,repeat_last_n)};
  if(out&&capacity>=sizeof(fields)/sizeof(*fields))memcpy(out,fields,sizeof(fields));
  return sizeof(fields)/sizeof(*fields);
}
