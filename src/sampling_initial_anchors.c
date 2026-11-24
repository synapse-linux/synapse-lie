/* SPDX-License-Identifier: MIT */
/* PRIVATE opt-in observer metadata. No numerical operation or model execution. */
#include "lie/sampling_initial_anchors.h"
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
               FLT_MAX_EXP==128 && FLT_MIN_EXP==-125,
               "Initial sampling fingerprints require binary32");
#define ARRAY_LIMIT 1048576u
#define LINE_LIMIT 1024u
#define FOOTER_RESERVE 512u
#define BYTE_LIMIT (UINT64_C(64)*1024*1024)
#define FNV_OFFSET UINT64_C(14695981039346656037)
typedef struct {uint64_t job;uint32_t first_kind;bool written;} entry;
struct lie_sampling_initial_anchors {
  int fd;
  pthread_mutex_t gate;
  lie_sampling_initial_anchor_options options;
  lie_sampling_initial_anchor_info info;
  lie_core_sampling_observer forward;
  entry *entries;
  size_t capacity;
};
static lie_status refuse(lie_error *e,lie_status rc,const char *text) {
  if(e)snprintf(e->message,sizeof(e->message),"%s",text);
  return rc;
}
void lie_sampling_initial_anchor_options_init(lie_sampling_initial_anchor_options *o) {
  if(o)*o=(lie_sampling_initial_anchor_options){LIE_SAMPLING_INITIAL_ANCHOR_ABI,
    sizeof(*o),LIE_SAMPLING_INITIAL_ANCHOR_MAX_JOBS,UINT64_C(32)*1024*1024,
    LIE_CORE_SAMPLING_MAX_EVENTS};
}
void lie_sampling_initial_anchor_info_init(lie_sampling_initial_anchor_info *i) {
  if(i)*i=(lie_sampling_initial_anchor_info){.abi_version=LIE_SAMPLING_INITIAL_ANCHOR_ABI,
    .struct_bytes=sizeof(*i)};
}
static bool valid_info(const lie_sampling_initial_anchor_info *i) {
  return i && i->abi_version==LIE_SAMPLING_INITIAL_ANCHOR_ABI && i->struct_bytes==sizeof(*i);
}
static void failed(lie_sampling_initial_anchors *a,int code,bool limit) {
  a->info.failed=1;a->info.limit_reached|=limit;
  if(code&&!a->info.system_error)a->info.system_error=code;
}
static bool write_all(lie_sampling_initial_anchors *a,const char *data,size_t size) {
  while(size) {
    ssize_t n=write(a->fd,data,size);
    if(n<0&&errno==EINTR)continue;
    if(n<=0){failed(a,n<0?errno:EIO,false);return false;}
    data+=(size_t)n;size-=(size_t)n;a->info.bytes_written+=(uint64_t)n;
  }
  return true;
}
static uint64_t hash_bytes(uint64_t h,const unsigned char *p,size_t size) {
  for(size_t i=0;i<size;++i){h^=p[i];h*=UINT64_C(1099511628211);}return h;
}
static uint64_t hash_words(uint64_t h,const void *data,size_t count) {
  const unsigned char *p=data;
  for(size_t i=0;i<count;++i) {
    uint32_t word;memcpy(&word,p+i*4,4);
    unsigned char little[4];
    for(unsigned j=0;j<4;++j)little[j]=(unsigned char)(word>>(8*j));
    h=hash_bytes(h,little,4);
  }
  return h;
}
static entry *job_entry(lie_sampling_initial_anchors *a,uint64_t job,uint32_t kind) {
  if(!job){failed(a,0,false);return NULL;}
  uint64_t h=job;h^=h>>30;h*=UINT64_C(0xbf58476d1ce4e5b9);
  h^=h>>27;h*=UINT64_C(0x94d049bb133111eb);h^=h>>31;
  size_t at=(size_t)h&(a->capacity-1);
  for(size_t i=0;i<a->capacity;++i) {
    entry *e=a->entries+at;
    if(e->job==job)return e;
    if(!e->job) {
      if(a->info.jobs>=a->options.max_jobs){failed(a,0,true);return NULL;}
      *e=(entry){job,kind,false};++a->info.jobs;return e;
    }
    at=(at+1)&(a->capacity-1);
  }
  failed(a,0,true);return NULL;
}
static bool valid_decision(const lie_sampling_observation *d,
                           const lie_sampling_scope_controls *c) {
  return d && c && d->abi_version==LIE_SAMPLING_OBSERVER_ABI && d->struct_bytes==sizeof(*d) &&
    c->abi_version==LIE_SAMPLING_SCOPE_ABI && c->struct_bytes==sizeof(*c) &&
    d->kind>=LIE_SAMPLING_OBSERVE_TARGET_DRAW && d->kind<=LIE_SAMPLING_OBSERVE_VERIFICATION &&
    d->deferred<=1 && d->logits && d->logit_count && d->logit_count<=ARRAY_LIMIT &&
    d->history_count<=ARRAY_LIMIT && (!d->history_count||d->history) &&
    c->dry_history.counts[0]<=ARRAY_LIMIT &&
    c->dry_history.counts[1]<=ARRAY_LIMIT-c->dry_history.counts[0] &&
    (!c->dry_history.counts[0]||c->dry_history.spans[0]) &&
    (!c->dry_history.counts[1]||c->dry_history.spans[1]);
}
static void observe(void *context,const lie_core_sampling_event *event) {
  lie_sampling_initial_anchors *a=context;
  pthread_mutex_lock(&a->gate);
  if(a->info.source_events<UINT64_MAX)++a->info.source_events;
  else failed(a,0,true);
  if(a->info.source_events>a->options.max_source_events)failed(a,0,true);
  if(!event || event->abi_version!=LIE_CORE_SAMPLING_OBSERVER_ABI ||
     event->struct_bytes!=sizeof(*event) || event->kind<LIE_CORE_SAMPLING_BEGIN ||
     event->kind>LIE_CORE_SAMPLING_END || event->kind==LIE_CORE_SAMPLING_MISSED)failed(a,0,false);
  if(!a->info.failed && event->kind==LIE_CORE_SAMPLING_DECISION) {
    const lie_sampling_observation *d=event->decision;
    const lie_sampling_scope_controls *controls=event->controls;
    if(!valid_decision(d,controls))failed(a,0,false);
    else {
      entry *e=job_entry(a,event->job_id,d->kind);
      if(e && !e->written && d->kind==LIE_SAMPLING_OBSERVE_TARGET_DRAW) {
        const size_t identity=event->output_identity?strnlen(event->output_identity,64):0;
        if(identity==64)failed(a,0,false);
        else {
          uint64_t history=hash_words(FNV_OFFSET,d->history,d->history_count);
          uint64_t dry=hash_words(FNV_OFFSET,controls->dry_history.spans[0],controls->dry_history.counts[0]);
          dry=hash_words(dry,controls->dry_history.spans[1],controls->dry_history.counts[1]);
          uint64_t logits=hash_words(FNV_OFFSET,d->logits,d->logit_count);
          uint64_t identity_hash=hash_bytes(FNV_OFFSET,(const unsigned char *)event->output_identity,identity);
          char line[LINE_LIMIT];
          int n=snprintf(line,sizeof(line),
            "{\"kind\":\"initial_target\",\"job\":%"PRIu64",\"position\":%u,\"reserved\":%u,"
            "\"flags\":%u,\"first_kind\":%u,\"deferred\":%u,\"token\":%u,"
            "\"rng_before\":%"PRIu64",\"rng_after\":%"PRIu64",\"configured_seed\":%"PRId64","
            "\"logit_count\":%zu,\"logits_fnv64\":\"%016"PRIx64"\","
            "\"history_count\":%zu,\"history_fnv64\":\"%016"PRIx64"\","
            "\"dry_history_count\":%zu,\"dry_history_fnv64\":\"%016"PRIx64"\","
            "\"identity_fnv64\":\"%016"PRIx64"\"}\n",
            event->job_id,event->position_before,event->reserved_tokens,
            (unsigned)(event->reasoning_before|(event->forced<<1)),e->first_kind,d->deferred,d->token,
            d->rng_before,d->rng_after,controls->policy.seed,d->logit_count,logits,
            d->history_count,history,controls->dry_history.counts[0]+controls->dry_history.counts[1],dry,identity_hash);
          if(n<0 || (size_t)n>=sizeof(line))failed(a,0,true);
          else if((uint64_t)n>a->options.max_bytes-FOOTER_RESERVE-a->info.bytes_written)failed(a,0,true);
          else if(write_all(a,line,(size_t)n)) {
            e->written=true;++a->info.anchors;
            a->info.late_targets+=e->first_kind!=LIE_SAMPLING_OBSERVE_TARGET_DRAW;
            a->info.deferred_targets+=d->deferred!=0;
            a->info.forced_targets+=event->forced;
          }
        }
      }
    }
  }
  pthread_mutex_unlock(&a->gate);
  /* No borrowed event is retained, and no sink failure suppresses forwarding.
   * Calling outside our gate also permits independently synchronized sinks. */
  if(a->forward.observe)a->forward.observe(a->forward.context,event);
}
lie_status lie_sampling_initial_anchors_openat(int dir,
    const lie_sampling_initial_anchor_options *o,const lie_core_sampling_observer *forward,
    lie_sampling_initial_anchors **out,lie_error *error) {
  if(!o||!out||*out||o->abi_version!=LIE_SAMPLING_INITIAL_ANCHOR_ABI||o->struct_bytes!=sizeof(*o)||
     !o->max_jobs||o->max_jobs>LIE_SAMPLING_INITIAL_ANCHOR_MAX_JOBS||o->max_bytes<1024||
     o->max_bytes>BYTE_LIMIT||!o->max_source_events||o->max_source_events>LIE_CORE_SAMPLING_MAX_EVENTS||
     (forward&&(forward->abi_version!=LIE_CORE_SAMPLING_OBSERVER_ABI||
      forward->struct_bytes!=sizeof(*forward)||!forward->observe||!forward->max_events||
      forward->max_events>LIE_CORE_SAMPLING_MAX_EVENTS)))
    return refuse(error,LIE_INVALID,"invalid initial sampling anchor options");
  struct stat st;
  if(fstat(dir,&st)||!S_ISDIR(st.st_mode)||st.st_uid!=geteuid()||(st.st_mode&077))
    return refuse(error,LIE_INVALID,"initial sampling anchor directory must be owner-only");
  lie_sampling_initial_anchors *a=calloc(1,sizeof(*a));
  if(!a)return refuse(error,LIE_RESOURCE_LIMIT,"initial sampling anchor allocation failed");
  a->fd=-1;a->options=*o;a->capacity=2;
  while(a->capacity<(size_t)o->max_jobs*2)a->capacity*=2;
  a->entries=calloc(a->capacity,sizeof(*a->entries));
  if(!a->entries||pthread_mutex_init(&a->gate,NULL)) {
    free(a->entries);free(a);return refuse(error,LIE_RESOURCE_LIMIT,"initial sampling anchor allocation failed");
  }
  if(forward) {
    a->forward=*forward;
    if(a->options.max_source_events>forward->max_events)a->options.max_source_events=forward->max_events;
  }
  lie_sampling_initial_anchor_info_init(&a->info);
  a->fd=openat(dir,LIE_SAMPLING_INITIAL_ANCHOR_FILE,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  bool ok=a->fd>=0&&!fchmod(a->fd,0600)&&!fstat(a->fd,&st)&&S_ISREG(st.st_mode)&&
    st.st_uid==geteuid()&&!(st.st_mode&077)&&st.st_nlink==1;
  char header[LINE_LIMIT];
  int n=snprintf(header,sizeof(header),
    "{\"schema\":\"synapse-lie.sampling-initial-targets.v1\",\"mode\":\"initial-targets-only\","
    "\"max_jobs\":%u,\"max_bytes\":%"PRIu64",\"max_source_events\":%"PRIu64"}\n",
    o->max_jobs,o->max_bytes,a->options.max_source_events);
  if(ok)ok=n>0&&(size_t)n<sizeof(header)&&write_all(a,header,(size_t)n);
  if(!ok) {
    if(a->fd>=0)(void)close(a->fd);
    pthread_mutex_destroy(&a->gate);free(a->entries);free(a);
    return refuse(error,LIE_BACKEND_FAILED,"initial sampling anchor exclusive creation failed");
  }
  *out=a;return LIE_OK;
}
lie_status lie_sampling_initial_anchors_observer(lie_sampling_initial_anchors *a,
    lie_core_sampling_observer *out,lie_error *e) {
  if(!a||!out)return refuse(e,LIE_INVALID,"invalid initial sampling anchor observer");
  *out=(lie_core_sampling_observer){LIE_CORE_SAMPLING_OBSERVER_ABI,sizeof(*out),
    a->options.max_source_events,observe,a};return LIE_OK;
}
lie_status lie_sampling_initial_anchors_snapshot(lie_sampling_initial_anchors *a,
    lie_sampling_initial_anchor_info *out,lie_error *e) {
  if(!a||!valid_info(out))return refuse(e,LIE_INVALID,"invalid initial sampling anchor snapshot");
  pthread_mutex_lock(&a->gate);*out=a->info;pthread_mutex_unlock(&a->gate);return LIE_OK;
}
lie_status lie_sampling_initial_anchors_close(lie_sampling_initial_anchors **source,
    const lie_core_sampling_info *core,lie_sampling_initial_anchor_info *out,lie_error *e) {
  if(!source||!*source||!valid_info(out)||!core||core->abi_version!=LIE_CORE_SAMPLING_OBSERVER_ABI||
     core->struct_bytes!=sizeof(*core))return refuse(e,LIE_INVALID,"invalid initial sampling anchor close");
  lie_sampling_initial_anchors *a=*source;
  bool coverage=core->revision&&core->scopes&&!core->capture_failed&&!core->missed_events&&
    !core->incomplete_scopes&&core->delivered_events==a->info.source_events;
  if(!coverage||a->info.jobs!=a->info.anchors||a->info.late_targets||a->info.deferred_targets||a->info.forced_targets)
    failed(a,0,false);
  a->info.source_coverage=coverage&&!a->info.failed;
  char line[FOOTER_RESERVE];
  int n=snprintf(line,sizeof(line),
    "{\"kind\":\"footer\",\"bytes_before_footer\":%"PRIu64",\"source_events\":%"PRIu64","
    "\"jobs\":%"PRIu64",\"anchors\":%"PRIu64",\"missing_targets\":%"PRIu64","
    "\"late_targets\":%"PRIu64",\"deferred_targets\":%"PRIu64",\"forced_targets\":%"PRIu64","
    "\"source_coverage\":%u,\"failed\":%u,\"limit_reached\":%u}\n",
    a->info.bytes_written,a->info.source_events,a->info.jobs,a->info.anchors,
    a->info.jobs-a->info.anchors,a->info.late_targets,a->info.deferred_targets,a->info.forced_targets,
    a->info.source_coverage,a->info.failed,a->info.limit_reached);
  if(n<0||(size_t)n>=sizeof(line)||(uint64_t)n>a->options.max_bytes-a->info.bytes_written)failed(a,0,true);
  else if(!a->info.system_error)(void)write_all(a,line,(size_t)n);
  if(fsync(a->fd))failed(a,errno,false);
  if(close(a->fd))failed(a,errno,false);
  a->info.finished=1;if(a->info.failed)a->info.source_coverage=0;
  *out=a->info;*source=NULL;
  pthread_mutex_destroy(&a->gate);free(a->entries);free(a);
  return out->failed?refuse(e,LIE_BACKEND_FAILED,"initial sampling anchors incomplete"):LIE_OK;
}
