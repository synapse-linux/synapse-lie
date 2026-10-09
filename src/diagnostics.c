/* SPDX-License-Identifier: MIT */
#include "diagnostics.h"
#include <stddef.h>
void lie_diagnostics_info_init(lie_diagnostics_info *d) {
    if (!d) return;
    *d = (lie_diagnostics_info){.abi_version=LIE_DIAGNOSTICS_ABI,
        .struct_bytes=sizeof(*d), .valid=true};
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
