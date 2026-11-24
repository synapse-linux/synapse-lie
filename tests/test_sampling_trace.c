/* SPDX-License-Identifier: MIT */
/* HOST wire/lifetime fixtures only. No model, GPU or neural sampling. */
#include "lie/sampling_trace.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
static size_t written,fail_after=SIZE_MAX,short_write=SIZE_MAX;
static bool interrupt_write,fail_sync,fail_close;
ssize_t __real_write(int,const void *,size_t);
int __real_fsync(int);
int __real_close(int);
ssize_t __wrap_write(int fd,const void *p,size_t n) {
  if(interrupt_write){interrupt_write=false;errno=EINTR;return -1;}
  if(written>=fail_after){errno=ENOSPC;return -1;}
  if(n>fail_after-written)n=fail_after-written;
  if(n>short_write)n=short_write;
  ssize_t k=__real_write(fd,p,n);if(k>0)written+=(size_t)k;return k;
}
int __wrap_fsync(int fd) {if(fail_sync){errno=EIO;return -1;}return __real_fsync(fd);}
int __wrap_close(int fd) {
  int rc=__real_close(fd);if(fail_close){errno=EIO;return -1;}return rc;
}
static void reset(void) {
  written=0;fail_after=short_write=SIZE_MAX;interrupt_write=fail_sync=fail_close=false;
}
static lie_core_sampling_info core_info(uint64_t count) {
  return (lie_core_sampling_info){.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(lie_core_sampling_info),.revision=3,.delivered_events=count,
    .scopes=1,.enabled=1};
}
static int directory(int root,const char *name) {
  assert(!mkdirat(root,name,0700));
  int fd=openat(root,name,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);assert(fd>=0);return fd;
}
static lie_core_sampling_event event(lie_core_sampling_kind kind) {
  return (lie_core_sampling_event){LIE_CORE_SAMPLING_OBSERVER_ABI,
    sizeof(lie_core_sampling_event),kind,57,"fixture-output",19,3,true,false,LIE_OK,NULL,NULL,NULL};
}
static void push(lie_core_sampling_observer *o,lie_core_sampling_event *e) {
  o->observe(o->context,e);
}
static unsigned calls_as(lie_core_sampling_observer *o,bool large,uint64_t job,uint32_t token) {
  lie_core_sampling_event e=event(LIE_CORE_SAMPLING_BEGIN);e.job_id=job;push(o,&e);
  uint32_t bits[]={0x7fc01234,0x7f800000,0x80000000,0x3f800000};float logits[4];
  memcpy(logits,bits,sizeof(bits));
  uint32_t ids[]={2,0,3,1},history[128]={11,12,3,11};uint8_t mask[]={1,0,1,1};
  lie_sampling_penalty penalties[]={{11,3,1},{2,0,1}};
  float probabilities[]={0,.5f,.25f,.25f},bias[]={.125f,-0.0f,1,-1};
  lie_sampling_observation d={.abi_version=LIE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(d),
    .kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,.token=token,.rng_before=UINT64_MAX-2,.rng_after=17,
    .logits=logits,.logit_count=4,.logit_ids=ids,.allowed=mask,.allowed_count=4,
    .history=history,.history_count=large?128:4,.penalties=penalties,.penalty_count=2,
    .proposal_ids=ids,.proposal_probabilities=probabilities,.proposal_count=4,
    .proposal_token=0,.proposal_probability=.5f};
  lie_dry_options dry={LIE_DRY_ABI,sizeof(dry),1,1.75f,2,64};
  lie_dry_breaker breakers[]={{12,2,{7,9}},{11,0,{0}}};
  lie_sampling_scope_controls c={.abi_version=LIE_SAMPLING_SCOPE_ABI,.struct_bytes=sizeof(c),
    .policy={.temperature=.7f,.top_k=20,.top_p=.95f,.min_p=.01f,.min_keep=1,
             .seed=-1,.repeat_penalty=1.1f,.repeat_last_n=64,
             .frequency_penalty=.3f,.presence_penalty=-.2f},
    .dry=&dry,.breakers=breakers,.breaker_count=2,.logit_bias=bias,.logit_bias_count=4,
    .dry_history={{history,history+2},{2,2}}};
  e.kind=LIE_CORE_SAMPLING_DECISION;e.decision=&d;e.controls=&c;
  push(o,&e);d.kind=LIE_SAMPLING_OBSERVE_PROPOSAL;push(o,&e);
  d.kind=LIE_SAMPLING_OBSERVE_VERIFICATION;d.accepted=1;push(o,&e);
  d.kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW;d.deferred=1;push(o,&e);
  lie_mtp_outcome outcome={.status=LIE_OK,.tokens={3,1,2},.emitted=3,.position=22,
                           .drafted=2,.accepted=2};
  e.kind=LIE_CORE_SAMPLING_END;e.decision=NULL;e.controls=NULL;e.outcome=&outcome;push(o,&e);
  /* Poison every borrowed source before close; serialized records must own it. */
  memset(logits,0,sizeof(logits));memset(ids,0,sizeof(ids));memset(history,0,sizeof(history));
  return 6;
}
static unsigned calls(lie_core_sampling_observer *o,bool large) {
  return calls_as(o,large,57,3);
}
typedef struct {lie_core_sampling_observer *sink;bool inserted;} interleaved;
static void interleave(void *context,const lie_core_sampling_event *e) {
  interleaved *c=context;c->sink->observe(c->sink->context,e);
  if(e->kind==LIE_CORE_SAMPLING_DECISION&&!c->inserted) {
    c->inserted=true;
    (void)calls_as(c->sink,false,58,4); /* filtered, while job57 data is borrowed */
    (void)calls_as(c->sink,false,59,3);
  }
}
static void refuse(int root) {
  int fd=directory(root,"refusal");lie_sampling_trace *t=NULL;lie_error e={0};
  lie_sampling_trace_options good;lie_sampling_trace_options_init(&good);
  lie_sampling_trace_options bad=good;bad.abi_version++;
  assert(lie_sampling_trace_openat(fd,&bad,&t,&e)==LIE_INVALID&&!t);
  bad=good;bad.max_events=0;
  assert(lie_sampling_trace_openat(fd,&bad,&t,&e)==LIE_INVALID&&!t);
  bad=good;bad.max_events=LIE_SAMPLING_TRACE_MAX_EVENTS+1ull;
  assert(bad.max_events<=LIE_CORE_SAMPLING_MAX_EVENTS);
  assert(lie_sampling_trace_openat(fd,&bad,&t,&e)==LIE_INVALID&&!t);
  bad=good;bad.max_record_bytes=511;
  assert(lie_sampling_trace_openat(fd,&bad,&t,&e)==LIE_INVALID&&!t);
  bad=good;bad.max_bytes=LIE_SAMPLING_TRACE_MAX_BYTES+1;
  assert(lie_sampling_trace_openat(fd,&bad,&t,&e)==LIE_INVALID&&!t);
  assert(lie_sampling_trace_openat(-1,&good,&t,&e)==LIE_INVALID&&!t);
  assert(!fchmod(fd,0750));
  assert(lie_sampling_trace_openat(fd,&good,&t,&e)==LIE_INVALID&&!t);
  assert(!fchmod(fd,0700));
  assert(!symlinkat("/dev/null",fd,LIE_SAMPLING_TRACE_FILE));
  assert(lie_sampling_trace_openat(fd,&good,&t,&e)==LIE_BACKEND_FAILED&&!t);
  assert(!unlinkat(fd,LIE_SAMPLING_TRACE_FILE,0));
  assert(!close(fd));
}
static void run(int root,const char *name,unsigned mode) {
  reset();int dir=directory(root,name);
  lie_sampling_trace *t=NULL;lie_error e={0};lie_sampling_trace_options o;
  lie_sampling_trace_options_init(&o);o.max_bytes=65536;o.max_record_bytes=8192;o.max_events=32;
  if(mode==1){short_write=7;interrupt_write=true;}
  if(mode==2)o.max_events=2;
  if(mode==3)o.max_bytes=1024;
  if(mode==4)o.max_record_bytes=512;
  if(mode==5)fail_after=70;
  if(mode==6)fail_after=5;
  if(mode==8)fail_sync=true;
  if(mode==9)fail_close=true;
  mode_t previous=0;if(mode==15)previous=umask(0777);
  lie_status opened=lie_sampling_trace_openat(dir,&o,&t,&e);
  if(mode==15)umask(previous);
  if(mode==6){assert(opened==LIE_BACKEND_FAILED&&!t);reset();assert(!close(dir));return;}
  assert(opened==LIE_OK&&t);
  struct stat st;assert(!fstatat(dir,LIE_SAMPLING_TRACE_FILE,&st,AT_SYMLINK_NOFOLLOW));
  assert((st.st_mode&0777)==0600 && st.st_nlink==1);
  lie_sampling_trace *duplicate=NULL;
  assert(lie_sampling_trace_openat(dir,&o,&duplicate,&e)==LIE_BACKEND_FAILED&&!duplicate);
  lie_core_sampling_observer observer;assert(lie_sampling_trace_observer(t,&observer,&e)==LIE_OK);
  lie_sampling_trace_info info;lie_sampling_trace_info_init(&info);
  lie_sampling_trace_info wrong=info;wrong.struct_bytes--;
  assert(lie_sampling_trace_snapshot(t,&wrong,&e)==LIE_INVALID && wrong.struct_bytes==sizeof(wrong)-1);
  unsigned count=0;
  if(mode==10) {
    lie_core_sampling_event invalid=event(LIE_CORE_SAMPLING_DECISION);
    push(&observer,&invalid);count=1;
  } else if(mode==13 || mode==14) {
    float row[]={0,1};
    lie_sampling_observation d={.abi_version=LIE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(d),
      .kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,.logits=row,.logit_count=mode==13?1048577:2};
    lie_dry_options dry={LIE_DRY_ABI,sizeof(dry),1,1.75f,2,64};
    lie_dry_breaker breaker={.head=1,.tail_count=21};
    lie_sampling_scope_controls c={.abi_version=LIE_SAMPLING_SCOPE_ABI,.struct_bytes=sizeof(c),
      .dry=&dry,.breakers=&breaker,.breaker_count=1};
    lie_core_sampling_event invalid=event(LIE_CORE_SAMPLING_DECISION);
    invalid.decision=&d;invalid.controls=&c;push(&observer,&invalid);count=1;
  } else if(mode!=11)count=calls(&observer,mode==4);
  if(mode==7) {
    lie_core_sampling_event lost=event(LIE_CORE_SAMPLING_MISSED);
    lost.job_id=0;lost.output_identity=NULL;lost.position_before=lost.reserved_tokens=0;
    lost.status=LIE_RESOURCE_LIMIT;push(&observer,&lost);++count;
  }
  lie_core_sampling_info core=core_info(count);
  if(mode==7){core.capture_failed=1;core.missed_events=1;core.incomplete_scopes=1;}
  if(mode==12)core.delivered_events++;
  assert(lie_sampling_trace_snapshot(t,&info,&e)==LIE_OK && info.events_seen==count);
  assert(info.bytes_written<=o.max_bytes);
  lie_core_sampling_info invalid=core;invalid.struct_bytes--;
  assert(lie_sampling_trace_close(&t,&invalid,&info,&e)==LIE_INVALID&&t);
  bool selected=false;
  assert(lie_sampling_trace_close_selected(&t,&core,&info,&selected,&e)==LIE_INVALID&&t&&!selected);
  lie_status rc=lie_sampling_trace_close(&t,&core,&info,&e);assert(!t&&info.finished);
  bool own_failure=(mode>=2&&mode<=5)||mode==8||mode==9||mode==10||mode==13||mode==14;
  assert(rc==(own_failure?LIE_BACKEND_FAILED:LIE_OK));
  assert(info.failed==own_failure);
  assert(info.complete==(mode==0||mode==1||mode==15));
  if(mode==0||mode==1)assert(info.events_written==6&&info.decisions_written==4&&!info.dropped);
  if(mode==2||mode==3||mode==4)assert(info.limit_reached&&info.dropped);
  if(mode==5)assert(info.system_error==ENOSPC);
  if(mode==8||mode==9)assert(info.system_error==EIO);
  assert(info.bytes_written<=o.max_bytes);reset();assert(!close(dir));
}
static void selected_refuse(int root) {
  reset();int dir=directory(root,"selection-refusals");
  lie_sampling_trace *t=NULL;lie_error e={0};lie_sampling_trace_options o;
  lie_sampling_trace_options_init(&o);uint32_t ids[17]={0};
  assert(lie_sampling_trace_open_selectedat(dir,&o,NULL,1,&t,&e)==LIE_INVALID);
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,0,&t,&e)==LIE_INVALID);
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,17,&t,&e)==LIE_INVALID);
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,2,&t,&e)==LIE_INVALID);
  assert(lie_sampling_trace_open_selected_boundedat(dir,&o,ids,1,0,&t,&e)==LIE_INVALID);
  assert(lie_sampling_trace_open_selected_boundedat(dir,&o,ids,1,
      LIE_CORE_SAMPLING_MAX_EVENTS+1ull,&t,&e)==LIE_INVALID);
  assert(!t);
  assert(!fchmod(dir,0750));
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,1,&t,&e)==LIE_INVALID);
  assert(!fchmod(dir,0700));
  assert(!symlinkat("/dev/null",dir,LIE_SAMPLING_SELECTION_FILE));
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,1,&t,&e)==LIE_BACKEND_FAILED&&!t);
  assert(!unlinkat(dir,LIE_SAMPLING_SELECTION_FILE,0));
  assert(!symlinkat("/dev/null",dir,LIE_SAMPLING_TRACE_FILE));
  assert(lie_sampling_trace_open_selectedat(dir,&o,ids,1,&t,&e)==LIE_BACKEND_FAILED&&!t);
  assert(!close(dir));
}
static void selected_run(int root,const char *name,unsigned mode) {
  reset();int dir=directory(root,name);
  lie_sampling_trace *t=NULL;lie_error e={0};lie_sampling_trace_options o;
  lie_sampling_trace_options_init(&o);o.max_bytes=65536;o.max_record_bytes=8192;o.max_events=32;
  uint32_t ids[]={mode==1?9:3,UINT32_MAX};
  if(mode==3)o.max_events=2;
  if(mode==4)o.max_bytes=1024;
  if(mode==5)o.max_record_bytes=512;
  if(mode==12)fail_after=10;
  if(mode==13)fail_sync=true;
  if(mode==14)fail_close=true;
  if(mode==15){short_write=7;interrupt_write=true;}
  mode_t previous=0;if(mode==16)previous=umask(0777);
  const uint64_t source_cap=mode==11?32:LIE_CORE_SAMPLING_MAX_EVENTS;
  lie_status rc=mode==11?
      lie_sampling_trace_open_selected_boundedat(dir,&o,ids,2,source_cap,&t,&e):
      lie_sampling_trace_open_selectedat(dir,&o,ids,2,&t,&e);
  if(mode==16)umask(previous);
  if(mode>=12&&mode<=14) {
    assert(rc==LIE_BACKEND_FAILED&&!t);reset();assert(!close(dir));return;
  }
  assert(rc==LIE_OK&&t);ids[0]=0; /* copied policy cannot change after open */
  for(unsigned i=0;i<2;++i) {
    struct stat st;const char *file=i?LIE_SAMPLING_TRACE_FILE:LIE_SAMPLING_SELECTION_FILE;
    assert(!fstatat(dir,file,&st,AT_SYMLINK_NOFOLLOW));
    assert((st.st_mode&0777)==0600&&st.st_nlink==1);
  }
  lie_sampling_trace *duplicate=NULL;uint32_t id=3;
  assert(lie_sampling_trace_open_selectedat(dir,&o,&id,1,&duplicate,&e)==LIE_BACKEND_FAILED&&!duplicate);
  lie_core_sampling_observer observer;
  assert(lie_sampling_trace_observer(t,&observer,&e)==LIE_OK);
  assert(observer.max_events==source_cap);
  unsigned count;
  if(mode==17) {
    lie_sampling_observation d={.abi_version=LIE_SAMPLING_OBSERVER_ABI,
      .struct_bytes=sizeof(d),.token=9,.kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW};
    lie_sampling_scope_controls c={.abi_version=LIE_SAMPLING_SCOPE_ABI,.struct_bytes=sizeof(c)};
    lie_core_sampling_event invalid=event(LIE_CORE_SAMPLING_DECISION);
    invalid.decision=&d;invalid.controls=&c;push(&observer,&invalid);count=1;
  }else if(mode==6||mode==7) {
    lie_core_sampling_event invalid=event(mode==6?LIE_CORE_SAMPLING_MISSED:LIE_CORE_SAMPLING_DECISION);
    push(&observer,&invalid);count=1;
  }else if(mode==2) {
    interleaved c={.sink=&observer};
    lie_core_sampling_observer bridge=observer;bridge.observe=interleave;bridge.context=&c;
    count=calls(&bridge,false)+12;assert(c.inserted);
  }else {
    if(mode==18)fail_after=written+70;
    count=calls(&observer,mode==5);
  }
  if(mode==11) {
    lie_core_sampling_event begin=event(LIE_CORE_SAMPLING_BEGIN);
    while(count<=source_cap){push(&observer,&begin);++count;}
  }
  if(mode==19) {
    /* The original full suite exceeded 4M source callbacks while writing only
     * 750 selected decisions. Cross that old ceiling without growing records. */
    const uint64_t historical_source_events=4u*1024u*1024u+493331u;
    lie_core_sampling_event begin=event(LIE_CORE_SAMPLING_BEGIN);
    while(count<historical_source_events){push(&observer,&begin);++count;}
  }
  lie_core_sampling_info core=core_info(count);
  if(mode==6){core.capture_failed=1;core.missed_events=1;core.incomplete_scopes=1;}
  if(mode==8)++core.delivered_events;
  if(mode==9)fail_sync=true;
  if(mode==10)fail_close=true;
  lie_sampling_trace_info out;lie_sampling_trace_info_init(&out);
  lie_sampling_trace_info before=out;
  assert(lie_sampling_trace_close(&t,&core,&out,&e)==LIE_INVALID&&t);
  assert(!memcmp(&out,&before,sizeof(out)));
  bool complete=true;
  assert(lie_sampling_trace_close_selected(&t,&core,&out,NULL,&e)==LIE_INVALID&&t);
  lie_core_sampling_info invalid=core;--invalid.struct_bytes;
  assert(lie_sampling_trace_close_selected(&t,&invalid,&out,&complete,&e)==LIE_INVALID&&t&&complete);
  rc=lie_sampling_trace_close_selected(&t,&core,&out,&complete,&e);
  bool failed=(mode>=3&&mode<=11)||mode==17||mode==18;
  assert(!t&&out.finished&&!out.complete&&out.events_seen==count);
  assert(rc==(failed?LIE_BACKEND_FAILED:LIE_OK));
  assert(out.failed==failed&&complete==!failed);
  if(mode==0||mode==15||mode==16||mode==19)assert(out.events_written==4&&!out.dropped);
  if(mode==1)assert(!out.events_written&&!out.dropped);
  if(mode==2)assert(out.events_written==8&&out.events_seen==18&&!out.dropped);
  if(mode==3||mode==4||mode==5||mode==11)assert(out.limit_reached);
  if(mode==9||mode==10)assert(out.system_error==EIO);
  if(mode==18)assert(out.system_error==ENOSPC);
  reset();assert(!close(dir));
}
int main(int argc,char **argv) {
  assert(argc==2);int root=open(argv[1],O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);assert(root>=0);
  refuse(root);
  const char *names[]={"roundtrip","short-writes","event-cap","byte-cap","record-cap",
    "io-record","io-header","core-incomplete","sync-fault","close-fault",
    "invalid-event","empty","count-mismatch","oversized-row","bad-tail","restrictive-umask"};
  for(unsigned i=0;i<sizeof(names)/sizeof(*names);++i)run(root,names[i],i);
  selected_refuse(root);
  const char *selection_names[]={"selected","selected-empty","selected-jobs",
    "selected-event-cap","selected-byte-cap","selected-record-cap","selected-missed",
    "selected-invalid","selected-count-mismatch","selected-sync-fault","selected-close-fault",
    "selected-source-cap","selected-policy-write-fault","selected-policy-sync-fault",
    "selected-policy-close-fault","selected-short-writes","selected-restrictive-umask",
    "selected-invalid-unmatched","selected-row-write-fault","selected-past-legacy-source"};
  for(unsigned i=0;i<sizeof(selection_names)/sizeof(*selection_names);++i)
    selected_run(root,selection_names[i],i);
  assert(!close(root));puts("Sampling trace bounds, borrowed data, private files and I/O faults: PASS (HOST-NOT-INFERENCE)");
}
