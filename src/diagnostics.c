/* SPDX-License-Identifier: MIT */
#include "diagnostics.h"
#include <stddef.h>
#include <time.h>
void lie_diagnostics_info_init(lie_diagnostics_info *d) {
    if (!d) return;
    *d = (lie_diagnostics_info){.abi_version=LIE_DIAGNOSTICS_ABI,
        .struct_bytes=sizeof(*d), .valid=true, .host_cpu_valid=true};
    d->prefill.valid=d->decode.valid=d->restore.valid=d->capture.valid=true;
    for (unsigned i=0;i<LIE_DIAGNOSTICS_PREFILL_BUCKETS;++i) d->prefill_sizes[i].valid=true;
    for (unsigned i=0;i<2;++i)d->prefill_shapes[i].valid=true;
}
void lie_diagnostics_add(lie_diagnostics_info *d,uint64_t *to,uint64_t value) {
    if (value>UINT64_MAX-*to) { *to=UINT64_MAX; d->valid=false; }
    else *to+=value;
}
uint64_t lie_diagnostics_service(lie_diagnostics_info *d) {
    uint64_t sum=0;
    lie_diagnostics_add(d,&sum,d->prefill.duration_ns);
    lie_diagnostics_add(d,&sum,d->decode.duration_ns);
    lie_diagnostics_add(d,&sum,d->restore.duration_ns);
    lie_diagnostics_add(d,&sum,d->capture.duration_ns);
    return sum;
}
void lie_diagnostics_turn(lie_diagnostics_info *d,uint64_t duration,uint64_t before,bool valid) {
    uint64_t after=lie_diagnostics_service(d);
    lie_diagnostics_add(d,&d->owner_turns,1);
    if (!valid || after<before || after-before>duration) { d->valid=false; return; }
    lie_diagnostics_add(d,&d->owner_ns,duration);
    lie_diagnostics_add(d,&d->owner_other_ns,duration-(after-before));
}
static bool host_cpu_clock(uint64_t *out) {
    struct timespec t;
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t) || t.tv_sec<0 || t.tv_nsec<0 ||
       t.tv_nsec>=1000000000 ||
       (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/1000000000)
        return false;
    *out=(uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
    return true;
}
void lie_host_cpu_begin(lie_host_cpu_probe *p,bool enabled) {
    *p=(lie_host_cpu_probe){.enabled=enabled,.valid=true};
    if(enabled&&!host_cpu_clock(&p->started))p->valid=false;
}
uint64_t lie_host_cpu_mark(lie_host_cpu_probe *p) {
    uint64_t now=0;
    if(p->enabled&&p->valid&&!host_cpu_clock(&now))p->valid=false;
    return now;
}
void lie_host_cpu_add(lie_host_cpu_probe *p,uint64_t started,uint64_t *bucket) {
    if(!p->enabled||!p->valid)return;
    uint64_t ended=lie_host_cpu_mark(p);
    if(!p->valid)return;
    if(ended<started||ended-started>UINT64_MAX-*bucket){p->valid=false;return;}
    *bucket+=ended-started;
}
static void host_cpu_publish(lie_diagnostics_info *d,uint64_t *to,uint64_t value) {
    if(value>UINT64_MAX-*to){*to=UINT64_MAX;d->valid=false;d->host_cpu_valid=false;}
    else *to+=value;
}
void lie_host_cpu_finish(lie_diagnostics_info *d,lie_host_cpu_probe *p) {
    if(!p->enabled)return;
    uint64_t ended=lie_host_cpu_mark(p);
    if(!p->valid||ended<p->started){d->host_cpu_valid=false;return;}
    host_cpu_publish(d,&d->owner_cpu_turns,1);
    host_cpu_publish(d,&d->owner_cpu_ns,ended-p->started);
    host_cpu_publish(d,&d->owner_snapshot_cpu_ns,p->snapshot_ns);
    host_cpu_publish(d,&d->owner_prepare_cpu_ns,p->prepare_ns);
    host_cpu_publish(d,&d->owner_steering_cpu_ns,p->steering_ns);
    host_cpu_publish(d,&d->owner_slot_scan_cpu_ns,p->slot_scan_ns);
    host_cpu_publish(d,&d->owner_store_cpu_ns,p->store_ns);
}
