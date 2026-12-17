/* SPDX-License-Identifier: MIT */
#include "scheduler.h"
#include "scheduler_policy.h"
#include <string.h>
void lie_schedule_info_init(lie_schedule_info *out) {
    if(out)*out=(lie_schedule_info){.abi_version=LIE_SCHEDULER_ABI,.struct_bytes=sizeof(*out)};
}
void lie_schedule_event_init(lie_schedule_event *out) {
    if(out)*out=(lie_schedule_event){.abi_version=LIE_SCHEDULER_ABI,.struct_bytes=sizeof(*out)};
}
void lie_scheduler_init(lie_scheduler *s, unsigned max_active) {
    memset(s,0,sizeof(*s));lie_schedule_info_init(&s->info);
    s->info.mode=lie_schedule_default(max_active);
    s->info.revision=1;s->info.counters_exact=true;
}
void lie_scheduler_count(lie_scheduler *s,uint64_t *value) {
    if(*value==UINT64_MAX)s->info.counters_exact=false;
    else ++*value;
}
unsigned lie_scheduler_pick(uint32_t mask,unsigned cursor) {
    if(cursor>=LIE_SCHEDULER_ROWS || mask>>LIE_SCHEDULER_ROWS)return LIE_SCHEDULER_ROWS;
    for(unsigned n=0;n<LIE_SCHEDULER_ROWS;++n) {
        unsigned i=(cursor+n)%LIE_SCHEDULER_ROWS;
        if(mask&(UINT32_C(1)<<i))return i;
    }
    return LIE_SCHEDULER_ROWS;
}
void lie_scheduler_record(lie_scheduler *s,const lie_schedule_event *event) {
    if(!s->info.trace_enabled)return;
    lie_scheduler_count(s,&s->info.trace_records);
    if(s->info.trace_pending==LIE_SCHEDULER_TRACE_CAPACITY) {
        lie_scheduler_count(s,&s->info.trace_dropped);return;
    }
    unsigned i=(s->trace_head+s->info.trace_pending)%LIE_SCHEDULER_TRACE_CAPACITY;
    s->events[i]=*event;s->events[i].serial=s->info.trace_records;
    ++s->info.trace_pending;
}
int lie_scheduler_next(lie_scheduler *s,lie_schedule_event *out) {
    if(!out||out->abi_version!=LIE_SCHEDULER_ABI||out->struct_bytes!=sizeof(*out))return -1;
    if(!s->info.trace_pending)return 0;
    *out=s->events[s->trace_head];s->trace_head=(s->trace_head+1)%LIE_SCHEDULER_TRACE_CAPACITY;
    --s->info.trace_pending;return 1;
}
