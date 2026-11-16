/* SPDX-License-Identifier: MIT */
/* Private bounded wire capture only. No numerical or model operation here. */
#include "lie/sampling_trace.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
               FLT_MAX_EXP==128 && FLT_MIN_EXP==-125,
               "Sampling traces require IEEE binary32");
_Static_assert(sizeof(size_t)<=8, "Sampling trace size fields are u64");
#define HEADER_BYTES 48u
#define FRAME_BYTES 32u
#define FOOTER_RESERVE 256u
#define ARRAY_LIMIT 1048576u
#define BREAKER_LIMIT 65536u
struct lie_sampling_trace {
  int fd;
  pthread_mutex_t gate;
  lie_sampling_trace_options options;
  lie_sampling_trace_info info;
  unsigned char *buffer;
  size_t used;
  bool overflow;
  uint32_t tokens[LIE_SAMPLING_SELECTION_MAX_TOKENS];
  size_t token_count;
  uint64_t max_source_events;
};
static lie_status fail(lie_error *e,lie_status status,const char *text) {
  if(e)snprintf(e->message,sizeof(e->message),"%s",text);
  return status;
}
void lie_sampling_trace_options_init(lie_sampling_trace_options *o) {
  if(o)*o=(lie_sampling_trace_options){LIE_SAMPLING_TRACE_ABI,sizeof(*o),
      UINT64_C(2)*1024*1024*1024,4096,8u*1024u*1024u};
}
void lie_sampling_trace_info_init(lie_sampling_trace_info *o) {
  if(o)*o=(lie_sampling_trace_info){.abi_version=LIE_SAMPLING_TRACE_ABI,
                                 .struct_bytes=sizeof(*o)};
}
static bool valid_info(const lie_sampling_trace_info *o) {
  return o && o->abi_version==LIE_SAMPLING_TRACE_ABI && o->struct_bytes==sizeof(*o);
}
static void increment(uint64_t *n) {if(*n<UINT64_MAX)++*n;}
static void broken(lie_sampling_trace *t,int code) {
  t->info.failed=1;if(!t->info.system_error)t->info.system_error=code;
}
static void drop(lie_sampling_trace *t,bool limit) {
  increment(&t->info.dropped);t->info.failed=1;t->info.limit_reached|=limit;
}
static bool write_all(lie_sampling_trace *t,const void *source,size_t n) {
  const unsigned char *p=source;
  while(n) {
    ssize_t k=write(t->fd,p,n);
    if(k<0 && errno==EINTR)continue;
    if(k<=0){broken(t,k<0?errno:EIO);return false;}
    p+=(size_t)k;n-=(size_t)k;t->info.bytes_written+=(uint64_t)k;
  }
  return true;
}
static void le32(unsigned char *p,uint32_t v) {
  for(unsigned i=0;i<4;++i)p[i]=(unsigned char)(v>>(8*i));
}
static void le64(unsigned char *p,uint64_t v) {
  for(unsigned i=0;i<8;++i)p[i]=(unsigned char)(v>>(8*i));
}
static bool little(void) {const uint32_t one=1;return *(const unsigned char *)&one==1;}
static void bytes(lie_sampling_trace *t,const void *p,size_t n) {
  if(t->overflow)return;
  if(n>t->options.max_record_bytes-t->used || (n&&!p)){t->overflow=true;return;}
  if(n)memcpy(t->buffer+t->used,p,n);
  t->used+=n;
}
static void u32(lie_sampling_trace *t,uint32_t v) {
  unsigned char b[4];le32(b,v);bytes(t,b,sizeof(b));
}
static void u64(lie_sampling_trace *t,uint64_t v) {
  unsigned char b[8];le64(b,v);bytes(t,b,sizeof(b));
}
static void f32(lie_sampling_trace *t,float v) {
  uint32_t b;memcpy(&b,&v,4);u32(t,b);
}
static void words(lie_sampling_trace *t,const void *p,size_t n) {
  if(n>ARRAY_LIMIT || (n&&!p)){t->overflow=true;return;}
  if(little()){bytes(t,p,n*4);return;}
  const unsigned char *b=p;
  for(size_t i=0;i<n && !t->overflow;++i){uint32_t v;memcpy(&v,b+i*4,4);u32(t,v);}
}
static uint64_t checksum(uint64_t h,const unsigned char *p,size_t n) {
  for(size_t i=0;i<n;++i){h^=p[i];h*=UINT64_C(1099511628211);}return h;
}
static bool frame(lie_sampling_trace *t,uint64_t ordinal) {
  unsigned char h[24]={ 'L','S','R','E','C','1',0,0 },end[8];
  le64(h+8,t->used);le64(h+16,ordinal);
  uint64_t sum=checksum(UINT64_C(14695981039346656037),h,sizeof(h));
  le64(end,checksum(sum,t->buffer,t->used));
  return write_all(t,h,sizeof(h)) && write_all(t,t->buffer,t->used) &&
         write_all(t,end,sizeof(end));
}
static bool valid_decision(const lie_sampling_observation *d,
                           const lie_sampling_scope_controls *c) {
  if(!d||!c||d->abi_version!=LIE_SAMPLING_OBSERVER_ABI||d->struct_bytes!=sizeof(*d)||
     c->abi_version!=LIE_SAMPLING_SCOPE_ABI||c->struct_bytes!=sizeof(*c)||
     d->kind<LIE_SAMPLING_OBSERVE_TARGET_DRAW||d->kind>LIE_SAMPLING_OBSERVE_VERIFICATION||
     d->accepted>1||d->deferred>1||
     !d->logits||!d->logit_count||d->logit_count>ARRAY_LIMIT||
     d->allowed_count>ARRAY_LIMIT||d->history_count>ARRAY_LIMIT||
     d->penalty_count>ARRAY_LIMIT||d->proposal_count>ARRAY_LIMIT||
     c->logit_bias_count>ARRAY_LIMIT||c->breaker_count>BREAKER_LIMIT||
     (d->allowed_count&&!d->allowed)||(d->history_count&&!d->history)||
     (d->penalty_count&&!d->penalties)||
     (d->proposal_count&&(!d->proposal_ids||!d->proposal_probabilities))||
     (c->logit_bias_count&&!c->logit_bias)||(c->breaker_count&&(!c->breakers||!c->dry))||
     c->dry_history.counts[0]>ARRAY_LIMIT||
     c->dry_history.counts[1]>ARRAY_LIMIT-c->dry_history.counts[0]||
     (c->dry_history.counts[0]&&!c->dry_history.spans[0])||
     (c->dry_history.counts[1]&&!c->dry_history.spans[1])||
     (!c->dry&&(c->dry_history.counts[0]||c->dry_history.counts[1])))
    return false;
  if(c->dry&&(c->dry->abi_version!=LIE_DRY_ABI||c->dry->struct_bytes!=sizeof(*c->dry)))return false;
  for(size_t i=0;i<c->breaker_count;++i)
    if(c->breakers[i].tail_count>LIE_DRY_BREAKER_TAIL_MAX)return false;
  return true;
}
static bool decision(lie_sampling_trace *t,const lie_sampling_observation *d,
                     const lie_sampling_scope_controls *c) {
  if(!valid_decision(d,c))return false;
  u32(t,d->kind);u32(t,d->token);u32(t,d->accepted);u32(t,d->deferred);
  u64(t,d->rng_before);u64(t,d->rng_after);
  u32(t,d->proposal_token);f32(t,d->proposal_probability);
  u64(t,d->logit_count);u64(t,d->logit_ids?d->logit_count:0);u64(t,d->allowed_count);
  u64(t,d->history_count);u64(t,d->penalty_count);u64(t,d->proposal_count);
  u64(t,c->logit_bias_count);u64(t,c->breaker_count);
  u64(t,c->dry_history.counts[0]+c->dry_history.counts[1]);
  const lie_sampling_policy *p=&c->policy;
  f32(t,p->temperature);u32(t,(uint32_t)p->top_k);f32(t,p->top_p);f32(t,p->min_p);
  u64(t,p->min_keep);u64(t,(uint64_t)p->seed);f32(t,p->repeat_penalty);
  u64(t,p->repeat_last_n);f32(t,p->frequency_penalty);f32(t,p->presence_penalty);
  u32(t,c->dry!=NULL);
  if(c->dry){f32(t,c->dry->multiplier);f32(t,c->dry->base);
    u32(t,c->dry->allowed_length);u32(t,c->dry->penalty_last_n);}
  words(t,d->logits,d->logit_count);
  if(d->logit_ids)words(t,d->logit_ids,d->logit_count);
  bytes(t,d->allowed,d->allowed_count);words(t,d->history,d->history_count);
  for(size_t i=0;i<d->penalty_count&&!t->overflow;++i){
    const lie_sampling_penalty *v=d->penalties+i;
    u32(t,v->token);u32(t,v->generated_count);u32(t,v->repeated);
  }
  words(t,d->proposal_ids,d->proposal_count);words(t,d->proposal_probabilities,d->proposal_count);
  words(t,c->logit_bias,c->logit_bias_count);
  words(t,c->dry_history.spans[0],c->dry_history.counts[0]);
  words(t,c->dry_history.spans[1],c->dry_history.counts[1]);
  for(size_t i=0;i<c->breaker_count&&!t->overflow;++i){
    const lie_dry_breaker *b=c->breakers+i;
    if(b->tail_count>LIE_DRY_BREAKER_TAIL_MAX)return false;
    u32(t,b->head);u32(t,b->tail_count);words(t,b->tail,b->tail_count);
  }
  return !t->overflow;
}
static bool valid_event(const lie_core_sampling_event *e) {
  if(!e||e->abi_version!=LIE_CORE_SAMPLING_OBSERVER_ABI||e->struct_bytes!=sizeof(*e)||
     e->kind<LIE_CORE_SAMPLING_BEGIN||e->kind>LIE_CORE_SAMPLING_END)return false;
  size_t identity=e->output_identity?strnlen(e->output_identity,64):0;
  if(identity==64)return false;
  if(e->kind==LIE_CORE_SAMPLING_DECISION)
    return !e->outcome && valid_decision(e->decision,e->controls);
  if(e->decision||e->controls)return false;
  if(e->kind!=LIE_CORE_SAMPLING_END)return !e->outcome;
  return e->outcome && e->outcome->emitted<=LIE_MTP_MAX_OUTPUT;
}
static bool encode(lie_sampling_trace *t,const lie_core_sampling_event *e) {
  if(!valid_event(e))return false;
  size_t identity=e->output_identity?strlen(e->output_identity):0;
  u32(t,e->kind);u32(t,e->reasoning_before|(e->forced<<1));u64(t,e->job_id);
  u32(t,e->position_before);u32(t,e->reserved_tokens);u32(t,e->status);u32(t,(uint32_t)identity);
  bytes(t,e->output_identity,identity);
  if(e->kind==LIE_CORE_SAMPLING_DECISION)
    return !e->outcome && decision(t,e->decision,e->controls);
  if(e->decision||e->controls)return false;
  if(e->kind!=LIE_CORE_SAMPLING_END)return !e->outcome && !t->overflow;
  const lie_mtp_outcome *o=e->outcome;
  if(!o||o->emitted>LIE_MTP_MAX_OUTPUT)return false;
  u32(t,o->status);u32(t,o->emitted);u32(t,o->stop);u32(t,o->position);
  u64(t,o->drafted);u64(t,o->accepted);words(t,o->tokens,o->emitted);
  return !t->overflow;
}
static void observe(void *context,const lie_core_sampling_event *event) {
  lie_sampling_trace *t=context;pthread_mutex_lock(&t->gate);
  increment(&t->info.events_seen);
  if(t->token_count) {
    if(t->info.events_seen>t->max_source_events){drop(t,true);goto done;}
    if(!valid_event(event)||event->kind==LIE_CORE_SAMPLING_MISSED){drop(t,false);goto done;}
    if(t->info.failed){drop(t,false);goto done;}
    if(event->kind!=LIE_CORE_SAMPLING_DECISION)goto done;
    bool selected=false;
    for(size_t i=0;i<t->token_count;++i)selected|=event->decision->token==t->tokens[i];
    if(!selected)goto done;
  }
  if(t->info.failed || t->info.events_written>=t->options.max_events){
    drop(t,t->info.events_written>=t->options.max_events);goto done;
  }
  t->used=0;t->overflow=false;
  if(!encode(t,event)){drop(t,t->overflow);goto done;}
  if(t->used+FRAME_BYTES>t->options.max_bytes-FOOTER_RESERVE-t->info.bytes_written){
    drop(t,true);goto done;
  }
  if(!frame(t,t->info.events_written+1)){drop(t,false);goto done;}
  increment(&t->info.events_written);
  if(event->kind==LIE_CORE_SAMPLING_DECISION)increment(&t->info.decisions_written);
done:
  pthread_mutex_unlock(&t->gate);
}
static bool selection_file(int dir,const lie_sampling_trace_options *o,
                           const uint32_t *tokens,size_t count,
                           uint64_t max_source_events) {
  int fd=openat(dir,LIE_SAMPLING_SELECTION_FILE,
      O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd<0)return false;
  struct stat st;
  bool ok=!fchmod(fd,0600)&&!fstat(fd,&st)&&S_ISREG(st.st_mode)&&
      st.st_uid==geteuid()&&!(st.st_mode&077)&&st.st_nlink==1;
  char data[1024];
  int n=snprintf(data,sizeof(data),
      "{\"schema\":\"synapse-lie.sampling-selection.v1\","
      "\"mode\":\"selected-decisions\",\"full_inference_coverage\":false,"
      "\"source_max_events\":%llu,\"max_events\":%llu,\"max_bytes\":%llu,"
      "\"max_record_bytes\":%u,\"tokens\":[",(unsigned long long)max_source_events,
      (unsigned long long)o->max_events,(unsigned long long)o->max_bytes,
      o->max_record_bytes);
  size_t used=n>0?(size_t)n:sizeof(data);
  for(size_t i=0;used<sizeof(data)&&i<count;++i) {
    n=snprintf(data+used,sizeof(data)-used,"%s%u",i?",":"",tokens[i]);
    if(n<0){used=sizeof(data);break;}
    used+=(size_t)n;
  }
  if(used+3>=sizeof(data))ok=false;
  else {memcpy(data+used,"]}\n",3);used+=3;}
  /* Reuse the same bounded write/EINTR/error path, without trace accounting. */
  lie_sampling_trace file={.fd=fd};
  if(ok)ok=write_all(&file,data,used);
  if(fsync(fd))ok=false;
  if(close(fd))ok=false;
  return ok;
}
static lie_status open_trace(int dir,const lie_sampling_trace_options *o,
    const uint32_t *tokens,size_t count,uint64_t max_source_events,
    lie_sampling_trace **out,lie_error *e) {
  if(!o||!out||*out||o->abi_version!=LIE_SAMPLING_TRACE_ABI||o->struct_bytes!=sizeof(*o)||
     o->max_bytes<1024||o->max_bytes>LIE_SAMPLING_TRACE_MAX_BYTES||!o->max_events||
     o->max_events>LIE_SAMPLING_TRACE_MAX_EVENTS||o->max_record_bytes<512||
     o->max_record_bytes>LIE_SAMPLING_TRACE_MAX_RECORD)
    return fail(e,LIE_INVALID,"invalid sampling trace options");
  struct stat st;
  if(fstat(dir,&st)||!S_ISDIR(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&077))
    return fail(e,LIE_INVALID,"sampling trace directory must be owner-only");
  lie_sampling_trace *t=calloc(1,sizeof(*t));
  if(!t)return fail(e,LIE_RESOURCE_LIMIT,"sampling trace allocation failed");
  t->fd=-1;t->buffer=malloc(o->max_record_bytes);t->options=*o;
  t->token_count=count;
  t->max_source_events=max_source_events;
  if(count)memcpy(t->tokens,tokens,count*sizeof(*tokens));
  if(!t->buffer || pthread_mutex_init(&t->gate,NULL)){
    free(t->buffer);free(t);return fail(e,LIE_RESOURCE_LIMIT,"sampling trace allocation failed");
  }
  lie_sampling_trace_info_init(&t->info);
  bool policy_ok=!count||selection_file(dir,o,tokens,count,max_source_events);
  if(policy_ok)t->fd=openat(dir,LIE_SAMPLING_TRACE_FILE,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  bool ok=t->fd>=0 && !fchmod(t->fd,0600) && !fstat(t->fd,&st) && S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
      !(st.st_mode&077) && st.st_nlink==1;
  unsigned char header[HEADER_BYTES]={'L','I','E','S','M','P','1',0};
  le32(header+8,1);le32(header+12,HEADER_BYTES);le64(header+16,o->max_bytes);
  le64(header+24,o->max_events);le64(header+32,o->max_record_bytes);
  le32(header+40,LIE_SAMPLING_SCOPE_ABI);le32(header+44,LIE_SAMPLING_OBSERVER_ABI);
  if(ok)ok=write_all(t,header,sizeof(header));
  if(!ok){
    if(t->fd>=0)(void)close(t->fd);
    pthread_mutex_destroy(&t->gate);free(t->buffer);free(t);
    return fail(e,LIE_BACKEND_FAILED,"sampling trace exclusive creation failed");
  }
  *out=t;return LIE_OK;
}
lie_status lie_sampling_trace_openat(int dir,const lie_sampling_trace_options *o,
    lie_sampling_trace **out,lie_error *e) {
  return open_trace(dir,o,NULL,0,0,out,e);
}
lie_status lie_sampling_trace_open_selectedat(int dir,const lie_sampling_trace_options *o,
    const uint32_t *tokens,size_t count,lie_sampling_trace **out,lie_error *e) {
  return lie_sampling_trace_open_selected_boundedat(dir,o,tokens,count,
      LIE_CORE_SAMPLING_MAX_EVENTS,out,e);
}
lie_status lie_sampling_trace_open_selected_boundedat(int dir,const lie_sampling_trace_options *o,
    const uint32_t *tokens,size_t count,uint64_t max_source_events,
    lie_sampling_trace **out,lie_error *e) {
  if(!tokens||!count||count>LIE_SAMPLING_SELECTION_MAX_TOKENS||
     !max_source_events||max_source_events>LIE_CORE_SAMPLING_MAX_EVENTS)
    return fail(e,LIE_INVALID,"invalid sampling selection");
  for(size_t i=0;i<count;++i)for(size_t j=0;j<i;++j)
    if(tokens[i]==tokens[j])return fail(e,LIE_INVALID,"duplicate sampling selection");
  return open_trace(dir,o,tokens,count,max_source_events,out,e);
}
lie_status lie_sampling_trace_observer(lie_sampling_trace *t,
                                      lie_core_sampling_observer *out,lie_error *e) {
  if(!t||!out)return fail(e,LIE_INVALID,"invalid sampling trace observer");
  *out=(lie_core_sampling_observer){LIE_CORE_SAMPLING_OBSERVER_ABI,sizeof(*out),
      t->token_count?t->max_source_events:t->options.max_events,observe,t};return LIE_OK;
}
lie_status lie_sampling_trace_snapshot(lie_sampling_trace *t,
                                      lie_sampling_trace_info *out,lie_error *e) {
  if(!t||!valid_info(out))return fail(e,LIE_INVALID,"invalid sampling trace snapshot");
  pthread_mutex_lock(&t->gate);*out=t->info;pthread_mutex_unlock(&t->gate);return LIE_OK;
}
static lie_status close_trace(lie_sampling_trace **source,
    const lie_core_sampling_info *core,lie_sampling_trace_info *out,
    bool *selection_complete,lie_error *e) {
  if(!source||!*source||!valid_info(out)||!core||core->abi_version!=LIE_CORE_SAMPLING_OBSERVER_ABI||
     core->struct_bytes!=sizeof(*core))return fail(e,LIE_INVALID,"invalid sampling trace close");
  lie_sampling_trace *t=*source;
  if((t->token_count!=0)!=(selection_complete!=NULL))
    return fail(e,LIE_INVALID,"sampling trace close mode mismatch");
  bool coverage=core->revision &&
      core->scopes && !core->capture_failed && !core->missed_events && !core->incomplete_scopes &&
      core->delivered_events==t->info.events_seen;
  if(selection_complete && (!coverage || t->info.events_seen>t->max_source_events))
    broken(t,0);
  t->info.complete=!t->token_count && !t->info.failed && t->info.decisions_written && coverage;
  t->used=0;t->overflow=false;
  u32(t,255);u32(t,t->info.complete);
  u64(t,t->info.bytes_written);u64(t,t->info.events_seen);u64(t,t->info.events_written);
  u64(t,t->info.decisions_written);u64(t,t->info.dropped);
  u32(t,t->info.failed);u32(t,t->info.limit_reached);u32(t,(uint32_t)t->info.system_error);
  u64(t,core->revision);u64(t,core->delivered_events);u64(t,core->missed_events);
  u64(t,core->scopes);u64(t,core->incomplete_scopes);u32(t,core->enabled);
  u32(t,core->capture_failed);u32(t,core->last_scope_status);u32(t,core->last_operation_status);
  if(!t->info.system_error && !t->overflow)(void)frame(t,t->info.events_written+1);
  if(fsync(t->fd))broken(t,errno);
  if(close(t->fd))broken(t,errno);
  t->info.finished=1;if(t->info.failed)t->info.complete=0;
  if(selection_complete)*selection_complete=!t->info.failed && coverage;
  *out=t->info;*source=NULL;
  pthread_mutex_destroy(&t->gate);free(t->buffer);free(t);
  return out->failed?fail(e,LIE_BACKEND_FAILED,"sampling trace incomplete"):LIE_OK;
}
lie_status lie_sampling_trace_close(lie_sampling_trace **source,
    const lie_core_sampling_info *core,lie_sampling_trace_info *out,lie_error *e) {
  return close_trace(source,core,out,NULL,e);
}
lie_status lie_sampling_trace_close_selected(lie_sampling_trace **source,
    const lie_core_sampling_info *core,lie_sampling_trace_info *out,
    bool *selection_complete,lie_error *e) {
  if(!selection_complete)return fail(e,LIE_INVALID,"missing sampling selection result");
  return close_trace(source,core,out,selection_complete,e);
}
