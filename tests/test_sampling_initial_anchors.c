/* SPDX-License-Identifier: MIT */
/* Synthetic HOST metadata/lifetime contract. No model or GPU inference. */
#include "lie/sampling_initial_anchors.h"
#include "lie/sampling_trace.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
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
ssize_t __wrap_write(int fd,const void *data,size_t count) {
  if(interrupt_write){interrupt_write=false;errno=EINTR;return -1;}
  if(written>=fail_after){errno=ENOSPC;return -1;}
  if(count>fail_after-written)count=fail_after-written;
  if(count>short_write)count=short_write;
  ssize_t n=__real_write(fd,data,count);if(n>0)written+=(size_t)n;return n;
}
int __wrap_fsync(int fd){if(fail_sync){errno=EIO;return -1;}return __real_fsync(fd);}
int __wrap_close(int fd){int rc=__real_close(fd);if(fail_close){errno=EIO;return -1;}return rc;}
static void reset(void){written=0;fail_after=short_write=SIZE_MAX;interrupt_write=fail_sync=fail_close=false;}
typedef struct {pthread_mutex_t gate;uint64_t count;lie_core_sampling_observer sink;} counter;
static void forward(void *context,const lie_core_sampling_event *event) {
  counter *c=context;pthread_mutex_lock(&c->gate);++c->count;pthread_mutex_unlock(&c->gate);
  if(c->sink.observe)c->sink.observe(c->sink.context,event);
}
static lie_core_sampling_observer forwarding(counter *c) {
  return (lie_core_sampling_observer){LIE_CORE_SAMPLING_OBSERVER_ABI,
    sizeof(lie_core_sampling_observer),LIE_CORE_SAMPLING_MAX_EVENTS,forward,c};
}
static void send(lie_core_sampling_observer *o,uint64_t job,unsigned kind,bool deferred,bool forced) {
  uint32_t bits[]={0x7fc01234,0x7f800000,0x80000000,0x3f800000};float logits[4];
  memcpy(logits,bits,sizeof(bits));uint32_t history[]={11,12,3,11};
  lie_sampling_observation d={.abi_version=LIE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(d),
    .kind=kind,.token=3,.rng_before=UINT64_MAX-7,.rng_after=19,.deferred=deferred,
    .logits=logits,.logit_count=4,.history=history,.history_count=4};
  lie_dry_options dry={LIE_DRY_ABI,sizeof(dry),1,1.75f,8,64};
  lie_sampling_scope_controls controls={.abi_version=LIE_SAMPLING_SCOPE_ABI,
    .struct_bytes=sizeof(controls),.policy={.temperature=1,.top_k=20,.top_p=.95f,.seed=-1},
    .dry=&dry,.dry_history={{history,history+2},{2,2}}};
  lie_core_sampling_event e={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(e),
    .kind=LIE_CORE_SAMPLING_DECISION,.job_id=job,.output_identity="fixture-output",.position_before=19,
    .reserved_tokens=3,.reasoning_before=true,.forced=forced,.decision=&d,.controls=&controls};
  o->observe(o->context,&e);
  assert(!memcmp(logits,bits,sizeof(bits))&&history[0]==11&&history[3]==11);
  assert(d.rng_before==UINT64_MAX-7&&d.rng_after==19&&d.token==3);
  memset(logits,0,sizeof(logits));memset(history,0,sizeof(history));
}
static void oversized(lie_core_sampling_observer *o) {
  float row=0;
  lie_sampling_observation d={.abi_version=LIE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(d),
    .kind=LIE_SAMPLING_OBSERVE_TARGET_DRAW,.logits=&row,.logit_count=1048577};
  lie_sampling_scope_controls c={.abi_version=LIE_SAMPLING_SCOPE_ABI,.struct_bytes=sizeof(c)};
  lie_core_sampling_event e={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,.struct_bytes=sizeof(e),
    .kind=LIE_CORE_SAMPLING_DECISION,.job_id=1,.reserved_tokens=1,.decision=&d,.controls=&c};
  o->observe(o->context,&e);
}
static int directory(int root,const char *name) {
  assert(!mkdirat(root,name,0700));
  int fd=openat(root,name,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);assert(fd>=0);return fd;
}
static lie_core_sampling_info core(uint64_t events) {
  return (lie_core_sampling_info){.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
    .struct_bytes=sizeof(lie_core_sampling_info),.revision=3,.delivered_events=events,.scopes=1,.enabled=1};
}
static void fixture_status(int dir,lie_status rc,const lie_sampling_initial_anchor_info *info,uint64_t forwarded) {
  char text[512];int n=snprintf(text,sizeof(text),
    "{\"writer_actual_status\":%d,\"finished\":%u,\"failed\":%u,\"source_coverage\":%u,"
    "\"source_events\":%"PRIu64",\"forwarded_events\":%"PRIu64"}\n",
    (int)rc,info?info->finished:0,info?info->failed:1,info?info->source_coverage:0,
    info?info->source_events:0,forwarded);
  assert(n>0&&(size_t)n<sizeof(text));
  int fd=openat(dir,"fixture-exit.json",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  assert(fd>=0&&__real_write(fd,text,(size_t)n)==n&&!__real_close(fd));
}
static void refusals(int root) {
  int dir=directory(root,"refusals");lie_sampling_initial_anchor_options good;
  lie_sampling_initial_anchor_options_init(&good);lie_sampling_initial_anchors *a=NULL;lie_error e={0};
  lie_sampling_initial_anchor_options bad=good;bad.abi_version++;
  assert(lie_sampling_initial_anchors_openat(dir,&bad,NULL,&a,&e)==LIE_INVALID&&!a);
  bad=good;bad.max_jobs=0;
  assert(lie_sampling_initial_anchors_openat(dir,&bad,NULL,&a,&e)==LIE_INVALID&&!a);
  bad=good;bad.max_jobs=LIE_SAMPLING_INITIAL_ANCHOR_MAX_JOBS+1;
  assert(lie_sampling_initial_anchors_openat(dir,&bad,NULL,&a,&e)==LIE_INVALID&&!a);
  bad=good;bad.max_bytes=1023;
  assert(lie_sampling_initial_anchors_openat(dir,&bad,NULL,&a,&e)==LIE_INVALID&&!a);
  bad=good;bad.max_source_events=0;
  assert(lie_sampling_initial_anchors_openat(dir,&bad,NULL,&a,&e)==LIE_INVALID&&!a);
  lie_core_sampling_observer invalid={0};
  assert(lie_sampling_initial_anchors_openat(dir,&good,&invalid,&a,&e)==LIE_INVALID&&!a);
  assert(!fchmod(dir,0750));
  assert(lie_sampling_initial_anchors_openat(dir,&good,NULL,&a,&e)==LIE_INVALID&&!a);
  assert(!fchmod(dir,0700));assert(!symlinkat("/dev/null",dir,LIE_SAMPLING_INITIAL_ANCHOR_FILE));
  assert(lie_sampling_initial_anchors_openat(dir,&good,NULL,&a,&e)==LIE_BACKEND_FAILED&&!a);
  assert(!close(dir));
}
typedef struct {lie_core_sampling_observer observer;uint64_t job;} threaded;
static void *thread_main(void *opaque) {
  threaded *t=opaque;
  for(unsigned i=0;i<8;++i)send(&t->observer,t->job,1,false,false);
  return NULL;
}
static void run(int root,const char *name,unsigned mode) {
  reset();int dir=directory(root,name);lie_sampling_initial_anchor_options options;
  lie_sampling_initial_anchor_options_init(&options);options.max_bytes=65536;options.max_jobs=16;
  if(mode==7)options.max_jobs=1;
  if(mode==8)options.max_source_events=1;
  if(mode==9)options.max_bytes=1024;
  if(mode==10)fail_after=5;
  if(mode==15){short_write=7;interrupt_write=true;}
  counter c={.gate=PTHREAD_MUTEX_INITIALIZER};lie_core_sampling_observer f=forwarding(&c);
  if(mode==18)f.max_events=1;
  lie_sampling_initial_anchors *a=NULL;lie_error error={0};
  mode_t previous=0;if(mode==16)previous=umask(0777);
  lie_status rc=lie_sampling_initial_anchors_openat(dir,&options,&f,&a,&error);
  if(mode==16)umask(previous);
  if(mode==10){assert(rc==LIE_BACKEND_FAILED&&!a);reset();fixture_status(dir,rc,NULL,0);assert(!close(dir));pthread_mutex_destroy(&c.gate);return;}
  assert(rc==LIE_OK&&a);
  struct stat st;assert(!fstatat(dir,LIE_SAMPLING_INITIAL_ANCHOR_FILE,&st,AT_SYMLINK_NOFOLLOW));
  assert((st.st_mode&0777)==0600&&st.st_nlink==1);
  lie_sampling_initial_anchors *other=NULL;
  assert(lie_sampling_initial_anchors_openat(dir,&options,NULL,&other,&error)==LIE_BACKEND_FAILED&&!other);
  lie_core_sampling_observer observer;
  assert(lie_sampling_initial_anchors_observer(a,&observer,&error)==LIE_OK);
  assert(observer.max_events==(mode==8||mode==18?1:LIE_CORE_SAMPLING_MAX_EVENTS));
  if(mode==11)fail_after=written+5;
  if(mode==2) {
    pthread_t threads[8];threaded contexts[8];
    for(size_t i=0;i<8;++i){contexts[i]=(threaded){observer,i+1};assert(!pthread_create(threads+i,NULL,thread_main,contexts+i));}
    for(size_t i=0;i<8;++i)assert(!pthread_join(threads[i],NULL));
    assert(c.count==64);
  } else if(mode==21) {
    lie_core_sampling_event missed={.abi_version=LIE_CORE_SAMPLING_OBSERVER_ABI,
      .struct_bytes=sizeof(missed),.kind=LIE_CORE_SAMPLING_MISSED};
    observer.observe(observer.context,&missed);
  } else if(mode==22)oversized(&observer);
  else if(mode==17) {
    /* Healthy empty metadata is not evidence that inference occurred. */
  } else if(mode==6)send(&observer,1,2,false,false);
  else {
    if(mode==3)send(&observer,1,2,false,false);
    uint64_t first=mode==1?UINT64_MAX:1,second=mode==1?UINT64_MAX-1:2;
    send(&observer,mode==19?0:first,1,mode==4,mode==5);
    if(mode==0||mode==1||mode==7||mode==8||mode==18)send(&observer,second,1,false,false);
    if(mode==0||mode==1){send(&observer,first,1,false,false);send(&observer,second,3,false,false);}
  }
  lie_sampling_initial_anchor_info info;lie_sampling_initial_anchor_info_init(&info);
  assert(lie_sampling_initial_anchors_snapshot(a,&info,&error)==LIE_OK&&info.source_events==c.count);
  lie_sampling_initial_anchor_info wrong=info;--wrong.struct_bytes;
  assert(lie_sampling_initial_anchors_snapshot(a,&wrong,&error)==LIE_INVALID);
  lie_core_sampling_info final=core(c.count),bad=final;--bad.struct_bytes;
  assert(lie_sampling_initial_anchors_close(&a,&bad,&info,&error)==LIE_INVALID&&a);
  if(mode==12)fail_sync=true;
  if(mode==13)fail_close=true;
  if(mode==14)++final.delivered_events;
  if(mode==20){final.capture_failed=1;final.missed_events=1;final.incomplete_scopes=1;}
  rc=lie_sampling_initial_anchors_close(&a,&final,&info,&error);
  bool expected_failure=(mode>=3&&mode<=14)||mode>=18;
  assert(rc==(expected_failure?LIE_BACKEND_FAILED:LIE_OK)&&!a&&info.finished);
  assert(info.failed==expected_failure&&info.source_coverage==!expected_failure);
  assert(info.source_events==c.count&&info.bytes_written<=options.max_bytes);
  if(mode==0||mode==1)assert(info.jobs==2&&info.anchors==2);
  if(mode==2)assert(info.jobs==8&&info.anchors==8);
  if(mode==6)assert(info.jobs==1&&info.anchors==0);
  if(mode==7||mode==8||mode==9||mode==18)assert(info.limit_reached);
  if(mode==11)assert(info.system_error==ENOSPC);
  if(mode==12||mode==13)assert(info.system_error==EIO);
  reset();fixture_status(dir,rc,&info,c.count);assert(!close(dir));pthread_mutex_destroy(&c.gate);
}
static void equal_files(int a,int b,const char *name) {
  int x=openat(a,name,O_RDONLY|O_NOFOLLOW),y=openat(b,name,O_RDONLY|O_NOFOLLOW);assert(x>=0&&y>=0);
  unsigned char left[4096],right[4096];
  for(;;){ssize_t n=read(x,left,sizeof(left)),m=read(y,right,sizeof(right));assert(n>=0&&n==m&&!memcmp(left,right,(size_t)n));if(!n)break;}
  assert(!close(x)&&!close(y));
}
static void coupling(int root) {
  reset();int plain=directory(root,"plain-selection"),both=directory(root,"anchored-selection");
  lie_sampling_trace_options opts;lie_sampling_trace_options_init(&opts);
  opts.max_bytes=65536;opts.max_events=32;opts.max_record_bytes=8192;
  uint32_t token=3;lie_sampling_trace *left=NULL,*right=NULL;lie_error error={0};
  assert(lie_sampling_trace_open_selectedat(plain,&opts,&token,1,&left,&error)==LIE_OK);
  assert(lie_sampling_trace_open_selectedat(both,&opts,&token,1,&right,&error)==LIE_OK);
  lie_core_sampling_observer base,forwarder,wrapped;
  assert(lie_sampling_trace_observer(left,&base,&error)==LIE_OK);
  assert(lie_sampling_trace_observer(right,&forwarder,&error)==LIE_OK);
  lie_sampling_initial_anchor_options options;lie_sampling_initial_anchor_options_init(&options);
  lie_sampling_initial_anchors *anchors=NULL;
  assert(lie_sampling_initial_anchors_openat(both,&options,&forwarder,&anchors,&error)==LIE_OK);
  assert(lie_sampling_initial_anchors_observer(anchors,&wrapped,&error)==LIE_OK);
  for(unsigned i=0;i<4;++i){send(&base,(i%2)+1,1,false,false);send(&wrapped,(i%2)+1,1,false,false);}
  lie_core_sampling_info final=core(4);lie_sampling_initial_anchor_info ai;lie_sampling_initial_anchor_info_init(&ai);
  assert(lie_sampling_initial_anchors_close(&anchors,&final,&ai,&error)==LIE_OK&&ai.anchors==2);
  lie_sampling_trace_info li,ri;lie_sampling_trace_info_init(&li);lie_sampling_trace_info_init(&ri);bool lc=false,rc=false;
  assert(lie_sampling_trace_close_selected(&left,&final,&li,&lc,&error)==LIE_OK&&lc);
  assert(lie_sampling_trace_close_selected(&right,&final,&ri,&rc,&error)==LIE_OK&&rc);
  equal_files(plain,both,LIE_SAMPLING_TRACE_FILE);equal_files(plain,both,LIE_SAMPLING_SELECTION_FILE);
  fixture_status(both,LIE_OK,&ai,ri.events_seen);
  assert(!close(plain)&&!close(both));
}
static void anchor_only(int root) {
  reset();int dir=directory(root,"anchor-only");lie_error e={0};
  lie_sampling_initial_anchor_options options;lie_sampling_initial_anchor_options_init(&options);
  lie_sampling_initial_anchors *a=NULL;
  assert(lie_sampling_initial_anchors_openat(dir,&options,NULL,&a,&e)==LIE_OK);
  lie_core_sampling_observer observer;
  assert(lie_sampling_initial_anchors_observer(a,&observer,&e)==LIE_OK);
  send(&observer,1,1,false,false);
  lie_core_sampling_info final=core(1);lie_sampling_initial_anchor_info out;lie_sampling_initial_anchor_info_init(&out);
  assert(lie_sampling_initial_anchors_close(&a,&final,&out,&e)==LIE_OK);
  assert(!a&&out.anchors==1&&out.source_events==1);
  fixture_status(dir,LIE_OK,&out,0);assert(!close(dir));
}
int main(int argc,char **argv) {
  assert(argc==1||argc==2);char temporary[]="/tmp/lie-initial-anchors-XXXXXX";
  const char *path=argc==2?argv[1]:mkdtemp(temporary);assert(path);
  int root=open(path,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);assert(root>=0);
  refusals(root);
  const char *names[]={"normal","interleaved","threaded","late","deferred","forced","missing",
    "job-cap","event-cap","byte-cap","header-write-fault","row-write-fault","sync-fault","close-fault",
    "source-mismatch","short-writes","restrictive-umask","empty","forward-source-bound","zero-job",
    "core-gap","missed-callback","oversized-target"};
  for(unsigned i=0;i<sizeof(names)/sizeof(*names);++i)run(root,names[i],i);
  coupling(root);anchor_only(root);assert(!close(root));
  puts("Initial target anchors: PASS (HOST-NOT-INFERENCE)");return 0;
}
