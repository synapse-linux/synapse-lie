/* SPDX-License-Identifier: MIT */
/* Owner/lifetime fixture only: eventfd completions, no model or device. */
#define lie_model_preparation fixture_no_preparation
#define lie_model_close fixture_model_close
#define lie_sequence_close fixture_sequence_close
#define lie_sequence_prefill fixture_sync_prefill
#include "fake_executor.c"
#undef lie_model_preparation
#undef lie_model_close
#undef lie_sequence_close
#undef lie_sequence_prefill
#include "preparation_fixture.h"
#include <errno.h>
#include <sys/eventfd.h>
#include <unistd.h>
lie_status lie_model_preparation(lie_model *,lie_preparation_api *,lie_error *);
lie_status lie_model_close(lie_model **,lie_error *);
lie_status lie_sequence_close(lie_sequence **,lie_error *);
lie_status lie_sequence_prefill(lie_sequence *,const int32_t *,size_t,lie_error *);

static struct {
    lie_model *model;
    lie_sequence *sequence;
    uint64_t ticket;
    unsigned position, tag;
    size_t count;
    int32_t tokens[16];
    bool done, failed, reported, released, bound;
} requests[4];
static pthread_mutex_t prep_gate=PTHREAD_MUTEX_INITIALIZER;
static unsigned capacity, submitted[16], poll_count;
static uint64_t next_ticket;
static int ready_fd=-1;
static bool bad_bind;
static unsigned outstanding(void) {
    unsigned count=0;
    for(unsigned i=0;i<4;++i)count+=requests[i].ticket!=0;
    return count;
}
void preparation_fixture_reset(unsigned slots, bool stale) {
    assert(slots && slots<=4 && !outstanding() && ready_fd==-1);
    memset(submitted,0,sizeof(submitted));poll_count=0;capacity=slots;bad_bind=stale;
    fake_calls_reset();fake_decode_delay_ns(0);
}
unsigned preparation_fixture_submitted(unsigned tag) {
    assert(tag<16);pthread_mutex_lock(&prep_gate);unsigned n=submitted[tag];
    pthread_mutex_unlock(&prep_gate);return n;
}
unsigned preparation_fixture_outstanding(void) {
    pthread_mutex_lock(&prep_gate);unsigned n=outstanding();pthread_mutex_unlock(&prep_gate);return n;
}
unsigned preparation_fixture_polls(void) {
    pthread_mutex_lock(&prep_gate);unsigned n=poll_count;pthread_mutex_unlock(&prep_gate);return n;
}
void preparation_fixture_complete(unsigned tag, bool failed) {
    pthread_mutex_lock(&prep_gate);
    unsigned found=0;
    for(unsigned i=0;i<capacity;++i)if(requests[i].ticket&&requests[i].tag==tag) {
        assert(!requests[i].done);requests[i].done=true;requests[i].failed=failed;++found;
    }
    assert(found==1&&ready_fd>=0);
    uint64_t one=1;assert(write(ready_fd,&one,sizeof(one))==(ssize_t)sizeof(one));
    pthread_mutex_unlock(&prep_gate);
}
static unsigned lookup(lie_model *m,uint64_t ticket) {
    owner(m);
    for(unsigned i=0;i<capacity;++i)if(requests[i].ticket==ticket) {
        assert(requests[i].model==m);return i;
    }
    assert(!"stale or double-retired preparation ticket");return 0;
}
static lie_status prepare_submit(lie_sequence *s,const int32_t *tokens,size_t count,
                                 uint64_t *ticket,lie_error *e) {
    (void)e;owner(s->model);assert(count>=2&&count<=16&&tokens[1]>0&&tokens[1]<16);
    pthread_mutex_lock(&prep_gate);
    unsigned i=0;for(;i<capacity&&requests[i].ticket;++i){}
    if(i==capacity){pthread_mutex_unlock(&prep_gate);return LIE_RESOURCE_LIMIT;}
    requests[i].model=s->model;requests[i].sequence=s;requests[i].position=s->position;
    requests[i].count=count;requests[i].tag=(unsigned)tokens[1];
    memcpy(requests[i].tokens,tokens,count*sizeof(*tokens));
    requests[i].ticket=++next_ticket;*ticket=next_ticket;
    ++submitted[requests[i].tag];
    pthread_mutex_unlock(&prep_gate);return LIE_OK;
}
static lie_status prepare_ready(lie_model *m,uint64_t ticket,bool *ready,lie_error *e) {
    (void)e;pthread_mutex_lock(&prep_gate);unsigned i=lookup(m,ticket);
    assert(!requests[i].released);*ready=requests[i].done;
    lie_status rc=requests[i].failed?LIE_BACKEND_FAILED:LIE_OK;
    pthread_mutex_unlock(&prep_gate);return rc;
}
static lie_status prepare_bind(lie_sequence *s,uint64_t ticket,lie_error *e) {
    pthread_mutex_lock(&prep_gate);unsigned i=lookup(s->model,ticket);
    assert(requests[i].sequence==s&&requests[i].position==s->position);
    assert(requests[i].done&&!requests[i].released&&!requests[i].bound);
    requests[i].bound=!bad_bind;
    pthread_mutex_unlock(&prep_gate);
    return bad_bind?error(e,LIE_INVALID,"stale prepared input fixture"):LIE_OK;
}
static lie_status prepare_release(lie_model *m,uint64_t ticket,lie_error *e) {
    (void)e;pthread_mutex_lock(&prep_gate);unsigned i=lookup(m,ticket);
    assert(!requests[i].released);requests[i].released=true;requests[i].sequence=NULL;
    if(requests[i].done&&!requests[i].failed)memset(&requests[i],0,sizeof(requests[i]));
    pthread_mutex_unlock(&prep_gate);return LIE_OK;
}
static lie_status prepare_progress(lie_model *m,uint32_t *remaining,lie_error *e) {
    owner(m);uint64_t signal;ssize_t n;
    do {n=read(ready_fd,&signal,sizeof(signal));}while(n<0&&errno==EINTR);
    assert(n==(ssize_t)sizeof(signal)||(n<0&&errno==EAGAIN));
    /* Drain before collection, with the queue authoritative. */
    pthread_mutex_lock(&prep_gate);++poll_count;bool failed=false;
    for(unsigned i=0;i<capacity;++i)if(requests[i].ticket&&requests[i].done) {
        if(requests[i].failed&&!requests[i].reported){failed=true;requests[i].reported=true;}
        if(requests[i].released)memset(&requests[i],0,sizeof(requests[i]));
    }
    *remaining=outstanding();pthread_mutex_unlock(&prep_gate);
    return failed?error(e,LIE_BACKEND_FAILED,"asynchronous preparation I/O failure"):LIE_OK;
}
static lie_status prepare_snapshot(lie_model *m,lie_preparation_info *out,lie_error *e) {
    (void)e;owner(m);
    lie_preparation_info i;lie_preparation_info_init(&i);
    i.available=i.timing_valid=true;i.owned_bytes=sizeof(requests);
    pthread_mutex_lock(&prep_gate);
    for(unsigned n=0;n<capacity;++n)if(requests[n].ticket){
        i.tickets+=!requests[n].released;i.io_outstanding+=!requests[n].done;
    }
    for(unsigned n=0;n<16;++n)i.submitted+=submitted[n];
    pthread_mutex_unlock(&prep_gate);*out=i;return LIE_OK;
}
lie_status lie_model_preparation(lie_model *m,lie_preparation_api *out,lie_error *e) {
    (void)e;owner(m);assert(ready_fd==-1);
    ready_fd=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);assert(ready_fd>=0);
    *out=(lie_preparation_api){LIE_PREPARATION_ABI,sizeof(*out),ready_fd,
        prepare_submit,prepare_ready,prepare_bind,prepare_release,prepare_progress,prepare_snapshot};
    return LIE_OK;
}
lie_status lie_sequence_prefill(lie_sequence *s,const int32_t *tokens,size_t count,lie_error *e) {
    owner(s->model);pthread_mutex_lock(&prep_gate);unsigned found=0;
    for(unsigned i=0;i<capacity;++i)if(requests[i].sequence==s) {
        assert(requests[i].bound&&requests[i].done&&!requests[i].released);
        assert(requests[i].count==count&&!memcmp(requests[i].tokens,tokens,count*sizeof(*tokens)));
        ++found;
    }
    assert(found==1);pthread_mutex_unlock(&prep_gate);
    return fixture_sync_prefill(s,tokens,count,e);
}
lie_status lie_sequence_close(lie_sequence **s,lie_error *e) {
    owner((*s)->model);pthread_mutex_lock(&prep_gate);
    for(unsigned i=0;i<capacity;++i)assert(requests[i].sequence!=*s);
    pthread_mutex_unlock(&prep_gate);return fixture_sequence_close(s,e);
}
lie_status lie_model_close(lie_model **m,lie_error *e) {
    owner(*m);pthread_mutex_lock(&prep_gate);assert(!outstanding());
    if(ready_fd>=0){assert(!close(ready_fd));ready_fd=-1;}
    pthread_mutex_unlock(&prep_gate);return fixture_model_close(m,e);
}
