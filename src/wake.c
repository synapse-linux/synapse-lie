/* SPDX-License-Identifier: MIT */
#include "lie/wake.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <unistd.h>
struct lie_wake { pthread_t owner;int notice,timer;uint32_t milliseconds;atomic_int failed; };
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status owner(lie_wake *w,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing reactor wake handle");
    return pthread_equal(w->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"Reactor wake belongs to another thread");
}
size_t lie_wake_storage(void) { return sizeof(lie_wake); }
lie_status lie_wake_create(const lie_wake_options *o,lie_wake **out,lie_error *e) {
    if(!o || !out || *out || !o->watchdog_ms || o->watchdog_ms>1000)return fail(e,LIE_INVALID,"Invalid reactor wake options");
    if(o->memory_budget_bytes<sizeof(lie_wake))return fail(e,LIE_RESOURCE_LIMIT,"Reactor wake exceeds metadata budget");
    lie_wake *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate reactor wake metadata");
    w->owner=pthread_self();w->milliseconds=o->watchdog_ms;atomic_init(&w->failed,0);
    w->notice=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC);w->timer=-1;
    if(w->notice>=0)w->timer=timerfd_create(CLOCK_MONOTONIC,TFD_NONBLOCK|TFD_CLOEXEC);
    if(w->timer<0) { if(w->notice>=0)close(w->notice);free(w);return fail(e,LIE_RESOURCE_LIMIT,"Cannot create reactor wake descriptors"); }
    *out=w;return LIE_OK;
}
lie_status lie_wake_arm(lie_wake *w,uint32_t armed,lie_error *e) {
    lie_status r=owner(w,e);if(r!=LIE_OK)return r;
    if(armed>1)return fail(e,LIE_INVALID,"Invalid reactor watchdog state");
    if(armed && atomic_load_explicit(&w->failed,memory_order_acquire))return fail(e,LIE_BACKEND_FAILED,"Reactor notification failed");
    struct itimerspec t={0};if(armed) { t.it_value.tv_sec=w->milliseconds/1000;t.it_value.tv_nsec=(long)(w->milliseconds%1000)*1000000;t.it_interval=t.it_value; }
    if(timerfd_settime(w->timer,0,&t,NULL))return fail(e,LIE_BACKEND_FAILED,"Cannot arm reactor watchdog");
    return LIE_OK;
}
void lie_wake_signal(lie_wake *w) {
    if(!w)return;
    uint64_t one=1;ssize_t n;do { n=write(w->notice,&one,sizeof(one)); } while(n<0 && errno==EINTR);
    if(n!=(ssize_t)sizeof(one) && !(n<0 && errno==EAGAIN))atomic_store_explicit(&w->failed,1,memory_order_release);
}
int lie_wake_fd(const lie_wake *w,unsigned kind) { return !w || kind>1?-1:kind?w->timer:w->notice; }
static int drain(int fd,uint64_t *out) {
    uint64_t value;ssize_t n;*out=0;
    for(;;) {
        n=read(fd,&value,sizeof(value));
        if(n==(ssize_t)sizeof(value)) { *out=UINT64_MAX-*out<value?UINT64_MAX:*out+value;continue; }
        if(n<0 && errno==EINTR)continue;
        return n<0 && errno==EAGAIN;
    }
}
lie_status lie_wake_drain(lie_wake *w,lie_wake_events *out,lie_error *e) {
    lie_status r=owner(w,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing reactor wake observations");
    lie_wake_events v={0};int a=drain(w->notice,&v.notifications),b=drain(w->timer,&v.watchdog_ticks);*out=v;
    if(!a || !b || atomic_load_explicit(&w->failed,memory_order_acquire))return fail(e,LIE_BACKEND_FAILED,"Reactor notification failed");
    return LIE_OK;
}
lie_status lie_wake_close(lie_wake **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing reactor wake destination");
    lie_wake *w=*handle;if(!w)return LIE_OK;lie_status r=owner(w,e);if(r!=LIE_OK)return r;
    /* Linux releases the descriptor even when close reports EINTR; no retry
     * against a potentially reused number. Callback quiescence is external. */
    int a=close(w->notice),b=close(w->timer);free(w);*handle=NULL;
    return a || b?fail(e,LIE_BACKEND_FAILED,"Cannot close reactor wake descriptors"):LIE_OK;
}
