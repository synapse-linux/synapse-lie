/* SPDX-License-Identifier: MIT */
#include "lie/expert_stream_plan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void option(lie_expert_stream_options *o,const char *name,const char *value) {
    lie_error e={0};assert(lie_expert_stream_option(o,name,value,&e)==LIE_OK);
}
static void bad(const char *name,const char *value,lie_status wanted) {
    lie_expert_stream_options o;lie_expert_stream_options_init(&o);
    lie_expert_stream_options before=o;lie_error e={0};
    assert(lie_expert_stream_option(&o,name,value,&e)==wanted);
    assert(!memcmp(&o,&before,sizeof(o)) && e.message[0]);
}
static void parsing(void) {
    lie_expert_stream_options o;lie_error e={0};
    lie_expert_stream_options_init(&o);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNKNOWN,&e)==LIE_OK);
    option(&o,"--ssd-streaming",NULL);
    option(&o,"--ssd-streaming-cache-experts","32gB");
    assert(o.cache_bytes==(UINT64_C(32)<<30) && !o.cache_experts);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_OK);
    lie_expert_stream_options before=o;
    assert(lie_expert_stream_option(&o,"--ssd-streaming-cache-experts","10",&e)==LIE_INVALID);
    assert(!memcmp(&o,&before,sizeof(o)));
    bad("--ssd-streaming","",LIE_INVALID);
    bad("--ssd-streaming-cold","on",LIE_INVALID);
    bad("--ssd-streaming-unknown",NULL,LIE_UNSUPPORTED);
    const char *invalid[]={NULL,"","0","-1","+1"," 1","1 ","1GiB","1.5GB",
        "0GB","4294967296","17179869184GB","18446744073709551616",
        "123456789012345678901234567890GB"};
    for(size_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i)
        bad("--ssd-streaming-cache-experts",invalid[i],LIE_INVALID);
    lie_expert_stream_options_init(&o);
    option(&o,"--ssd-streaming-cache-experts","4294967295");
    assert(o.cache_experts==UINT32_MAX);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_INVALID);
    option(&o,"--ssd-streaming",NULL);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_OK);
    lie_expert_stream_options_init(&o);
    option(&o,"--ssd-streaming-cache-experts","17179869183GB");
    assert(o.cache_bytes==UINT64_C(17179869183)*(UINT64_C(1)<<30));
    lie_expert_stream_options_init(&o);
    option(&o,"--ssd-streaming",NULL);
    option(&o,"--ssd-streaming-full-layers","0");
    option(&o,"--ssd-streaming-preload-experts","12");
    option(&o,"--ssd-streaming-cold",NULL);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_INVALID);
    assert(strstr(e.message,"preload"));
    o.preload_experts=0;
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_OK);
    o.cache_bytes=1;o.cache_experts=1;
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_INVALID);
    bad("--ssd-streaming-full-layers","-1",LIE_INVALID);
    bad("--ssd-streaming-preload-experts","4294967296",LIE_INVALID);
}
static void ram_not_implemented(void) {
    lie_expert_stream_options o;lie_error e={0};
    assert(!strcmp(lie_expert_stream_ram_implementation(),"NOT_IMPLEMENTED"));
    lie_expert_stream_options_init(&o);option(&o,"--ssd-streaming",NULL);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNKNOWN,&e)==LIE_UNSUPPORTED);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_DISCRETE,&e)==LIE_UNSUPPORTED);
    assert(strstr(e.message,"NOT_IMPLEMENTED"));
    option(&o,"--ssd-streaming-cache-ram","0");
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_DISCRETE,&e)==LIE_OK);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_OK);
    lie_expert_stream_options_init(&o);option(&o,"--ssd-streaming",NULL);
    option(&o,"--ssd-streaming-cache-ram","auto");
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_OK);
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_DISCRETE,&e)==LIE_UNSUPPORTED);
    lie_expert_stream_options_init(&o);option(&o,"--ssd-streaming",NULL);
    option(&o,"--ssd-streaming-cache-ram","64GB");
    assert(o.ram_bytes==(UINT64_C(64)<<30));
    for(int t=LIE_EXPERT_TOPOLOGY_UNIFIED;t<=LIE_EXPERT_TOPOLOGY_DISCRETE;++t) {
        assert(lie_expert_stream_options_check(&o,(lie_expert_topology)t,&e)==LIE_UNSUPPORTED);
        assert(strstr(e.message,"NOT_IMPLEMENTED"));
    }
    const char *invalid[]={NULL,"","64","00","0GB","-1","AUTO","1.5GB","18446744073709551616GB"};
    for(size_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i)
        bad("--ssd-streaming-cache-ram",invalid[i],LIE_INVALID);
    o.ram_mode=(lie_expert_ram_mode)99;
    assert(lie_expert_stream_options_check(&o,LIE_EXPERT_TOPOLOGY_UNIFIED,&e)==LIE_INVALID);
}
static int mru(const lie_expert_priority_candidate *a,
               const lie_expert_priority_candidate *b,const void *context) {
    /* Deliberately different test-only policy, not a shipped selectable mode. */
    assert(context && *(const unsigned *)context==17);
    return a->used>b->used ? -1 : a->used<b->used ? 1 : 0;
}
static uint32_t random_value(uint32_t *seed) {
    *seed=*seed*1664525u+1013904223u;return *seed;
}
static void policies(void) {
    const lie_expert_priority_rules *ds4=lie_expert_priority_default();
    assert(ds4 && ds4->version==1 && !strcmp(ds4->name,"ds4-selected-lru-v1"));
    lie_expert_priority_slot slots[]={{0,0},{7,1},{4,1},{4,1},{UINT64_MAX,0}};
    lie_error e={0};uint32_t chosen=123;
    assert(lie_expert_priority_victim(NULL,slots,5,&chosen,&e)==LIE_OK && chosen==2);
    unsigned context=17;lie_expert_priority_rules alternate=*ds4;
    alternate.name="test-only-mru";alternate.compare=mru;alternate.context=&context;
    assert(lie_expert_priority_victim(&alternate,slots,5,&chosen,&e)==LIE_OK && chosen==1);
    slots[0].eligible=1;
    assert(lie_expert_priority_victim(ds4,slots,5,&chosen,&e)==LIE_OK && chosen==0);
    /* Callback never receives the protected highest stamp or unused slot. */
    slots[0].eligible=0;
    for(size_t i=0;i<5;++i)slots[i].eligible=0;
    chosen=123;
    assert(lie_expert_priority_victim(&alternate,slots,5,&chosen,&e)==LIE_RESOURCE_LIMIT && chosen==123);
    slots[4].eligible=2;
    assert(lie_expert_priority_victim(ds4,slots,5,&chosen,&e)==LIE_INVALID && chosen==123);
    alternate.abi_version=99;
    assert(lie_expert_priority_victim(&alternate,slots,5,&chosen,&e)==LIE_INVALID && chosen==123);
    assert(lie_expert_priority_victim(ds4,NULL,5,&chosen,&e)==LIE_INVALID);
    assert(lie_expert_priority_victim(ds4,slots,0,&chosen,&e)==LIE_INVALID);
    assert(lie_expert_priority_victim(ds4,slots,LIE_EXPERT_PRIORITY_MAX_SLOTS+1,&chosen,&e)==LIE_INVALID);
    assert(lie_expert_priority_victim(ds4,slots,5,NULL,&e)==LIE_INVALID);
    /* Independent DS4 ordered-scan oracle on 10,000 bounded snapshots.
     * Eligibility substitutes owner-established protected-hit/prefetch masks;
     * this does NOT exercise a residency owner, I/O, route remapping or GPU. */
    uint32_t seed=1234;
    for(unsigned trial=0;trial<10000;++trial) {
        lie_expert_priority_slot views[31],saved[31];uint32_t expected=UINT32_MAX;
        uint64_t oldest=UINT64_MAX;
        for(uint32_t i=0;i<31;++i) {
            views[i]=(lie_expert_priority_slot){random_value(&seed)%23,random_value(&seed)%3==0};
            if(views[i].eligible && views[i].used<oldest) {oldest=views[i].used;expected=i;}
        }
        memcpy(saved,views,sizeof(views));chosen=123;
        lie_status result=lie_expert_priority_victim(NULL,views,31,&chosen,&e);
        assert(result==(expected==UINT32_MAX?LIE_RESOURCE_LIMIT:LIE_OK));
        assert(chosen==(expected==UINT32_MAX?123:expected));
        assert(!memcmp(saved,views,sizeof(views)));
    }
}
int main(void) {
    parsing();ram_not_implemented();policies();
    puts("Expert streaming host configuration and replaceable DS4 priority: PASS (NOT-INFERENCE)");
    return 0;
}
