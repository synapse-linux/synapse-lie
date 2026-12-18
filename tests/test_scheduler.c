/* SPDX-License-Identifier: MIT */
/* Bounded selection, observation and overflow fixtures. NOT-INFERENCE. */
#include "scheduler.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    lie_scheduler s;
    for(unsigned width=2;width<=LIE_SCHEDULER_ROWS;++width){
        lie_scheduler_init(&s,width);
        assert(s.info.mode==LIE_SCHEDULE_COLD_EXCLUSIVE&&s.info.revision==1&&s.info.counters_exact);
    }
    lie_scheduler_init(&s,1);
    assert(s.info.mode==LIE_SCHEDULE_FAIR&&s.info.revision==1&&s.info.counters_exact);
    assert(lie_scheduler_pick(0,0)==LIE_SCHEDULER_ROWS);
    assert(lie_scheduler_pick(256,0)==LIE_SCHEDULER_ROWS);
    assert(lie_scheduler_pick(1,8)==LIE_SCHEDULER_ROWS);
    unsigned cursor=0,served[8]={0};
    /* A permanently available row cannot starve any other admitted row. */
    for(unsigned turn=0;turn<800;++turn){
        unsigned i=lie_scheduler_pick(255,cursor);assert(i<8);
        ++served[i];cursor=(i+1)%8;
    }
    for(unsigned i=0;i<8;++i)assert(served[i]==100);
    assert(lie_scheduler_pick(0x81,7)==7&&lie_scheduler_pick(0x81,0)==0);
    lie_schedule_event event;lie_schedule_event_init(&event);
    event.kind=LIE_TRACE_PREFILL_END;event.rows=1;event.jobs[0]=77;
    lie_scheduler_record(&s,&event);assert(!s.info.trace_records);
    s.info.trace_enabled=true;
    for(unsigned i=0;i<131;++i){event.tokens[0]=i;lie_scheduler_record(&s,&event);}
    assert(s.info.trace_pending==128&&s.info.trace_dropped==3&&s.info.trace_records==131);
    lie_schedule_event bad={0},before=bad;assert(lie_scheduler_next(&s,&bad)==-1);
    assert(!memcmp(&before,&bad,sizeof(bad))&&s.info.trace_pending==128);
    for(unsigned i=0;i<64;++i){lie_schedule_event_init(&event);assert(lie_scheduler_next(&s,&event)==1&&event.serial==i+1&&event.tokens[0]==i);}
    for(unsigned i=0;i<64;++i){event.tokens[0]=200+i;lie_scheduler_record(&s,&event);}
    for(unsigned i=64;i<128;++i){assert(lie_scheduler_next(&s,&event)==1&&event.serial==i+1&&event.tokens[0]==i);}
    for(unsigned i=0;i<64;++i){assert(lie_scheduler_next(&s,&event)==1&&event.serial==132+i&&event.tokens[0]==200+i);}
    assert(!lie_scheduler_next(&s,&event)&&!s.info.trace_pending);
    s.info.turns=UINT64_MAX;lie_scheduler_count(&s,&s.info.turns);
    assert(s.info.turns==UINT64_MAX&&!s.info.counters_exact);
    puts("Bounded rotating selection, trace ownership/overflow and saturation: PASS (NOT-INFERENCE)");
}
