/* SPDX-License-Identifier: MIT */
#include "lie/expert_stream_plan.h"
#include <stdio.h>
#include <string.h>

enum {
    ENABLED=1u, COLD=2u, CACHE=4u, LAYERS=8u, PRELOAD=16u, RAM=32u,
    ALL=ENABLED|COLD|CACHE|LAYERS|PRELOAD|RAM
};
static lie_status fail(lie_error *e,lie_status code,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return code;
}
void lie_expert_stream_options_init(lie_expert_stream_options *o) {
    if(o)*o=(lie_expert_stream_options){.ram_mode=LIE_EXPERT_RAM_AUTO};
}
static int number(const char *s,size_t length,uint64_t limit,uint64_t *out) {
    if(!s || !length || length>20)return 0;
    uint64_t value=0;
    for(size_t i=0;i<length;++i) {
        if(s[i]<'0' || s[i]>'9')return 0;
        unsigned digit=(unsigned)(s[i]-'0');
        if(value>limit/10 || (value==limit/10 && digit>limit%10))return 0;
        value=value*10+digit;
    }
    *out=value;return 1;
}
static size_t value_length(const char *s) {
    /* Long/untrusted argv values never require an unbounded scan. */
    size_t n=0;if(!s)return 0;
    while(n<24 && s[n])++n;
    return n;
}
static int gib(const char *s,size_t n,uint64_t *out) {
    uint64_t value=0;
    if(!s || n<3 || n>=24 || (s[n-2]!='G' && s[n-2]!='g') ||
       (s[n-1]!='B' && s[n-1]!='b') ||
       !number(s,n-2,UINT64_MAX/(UINT64_C(1)<<30),&value) || !value)return 0;
    *out=value*(UINT64_C(1)<<30);return 1;
}
lie_status lie_expert_stream_option(lie_expert_stream_options *o,const char *name,
                                   const char *value,lie_error *e) {
    if(!o || !name)return fail(e,LIE_INVALID,"Missing expert streaming option");
    uint32_t bit=0;
    if(!strcmp(name,"--ssd-streaming"))bit=ENABLED;
    else if(!strcmp(name,"--ssd-streaming-cold"))bit=COLD;
    else if(!strcmp(name,"--ssd-streaming-cache-experts"))bit=CACHE;
    else if(!strcmp(name,"--ssd-streaming-full-layers"))bit=LAYERS;
    else if(!strcmp(name,"--ssd-streaming-preload-experts"))bit=PRELOAD;
    else if(!strcmp(name,"--ssd-streaming-cache-ram"))bit=RAM;
    else return fail(e,LIE_UNSUPPORTED,"Unknown expert streaming option");
    if(o->specified&bit)return fail(e,LIE_INVALID,"Duplicate expert streaming option");
    lie_expert_stream_options next=*o;
    uint64_t n=0;size_t length=value_length(value);
    if(bit==ENABLED || bit==COLD) {
        if(value)return fail(e,LIE_INVALID,"Expert streaming flag takes no value");
        if(bit==ENABLED)next.enabled=1;else next.cold=1;
    } else if(bit==CACHE) {
        if(gib(value,length,&n)) {next.cache_bytes=n;next.cache_experts=0;}
        else if(number(value,length,UINT32_MAX,&n) && n) {
            next.cache_experts=(uint32_t)n;next.cache_bytes=0;
        } else return fail(e,LIE_INVALID,"Expected expert count N or byte budget NGB");
    } else if(bit==RAM) {
        if(value && !strcmp(value,"auto")) {next.ram_mode=LIE_EXPERT_RAM_AUTO;next.ram_bytes=0;}
        else if(value && !strcmp(value,"0")) {next.ram_mode=LIE_EXPERT_RAM_OFF;next.ram_bytes=0;}
        else if(gib(value,length,&n)) {next.ram_mode=LIE_EXPERT_RAM_BYTES;next.ram_bytes=n;}
        else return fail(e,LIE_INVALID,"Expected RAM cache auto, 0 or NGB");
    } else {
        if(!number(value,length,UINT32_MAX,&n))return fail(e,LIE_INVALID,"Expected a nonnegative expert streaming count");
        if(bit==LAYERS)next.full_layers=(uint32_t)n;else next.preload_experts=(uint32_t)n;
    }
    next.specified|=bit;*o=next;return LIE_OK;
}
lie_status lie_expert_stream_options_validate(const lie_expert_stream_options *o,lie_error *e) {
    if(!o || o->enabled>1 || o->cold>1 || (o->specified&~ALL) ||
       (o->cache_experts && o->cache_bytes) ||
       o->ram_mode<LIE_EXPERT_RAM_OFF || o->ram_mode>LIE_EXPERT_RAM_BYTES ||
       (o->ram_mode==LIE_EXPERT_RAM_BYTES ? !o->ram_bytes : o->ram_bytes!=0))
        return fail(e,LIE_INVALID,"Invalid expert streaming configuration");
    if(!o->enabled) {
        if(o->specified || o->cold || o->cache_experts || o->cache_bytes ||
           o->full_layers || o->preload_experts || o->ram_bytes)
            return fail(e,LIE_INVALID,"Expert streaming options require --ssd-streaming");
        return LIE_OK;
    }
    if(o->cold && o->preload_experts)
        return fail(e,LIE_INVALID,"Cold expert streaming conflicts with explicit preload");
    if(o->ram_mode==LIE_EXPERT_RAM_BYTES)
        return fail(e,LIE_UNSUPPORTED,"NOT_IMPLEMENTED: additional RAM expert cache");
    return LIE_OK;
}
lie_status lie_expert_stream_options_check(const lie_expert_stream_options *o,
                                          lie_expert_topology topology,lie_error *e) {
    lie_status rc=lie_expert_stream_options_validate(o,e);
    if(rc!=LIE_OK || !o->enabled)return rc;
    if(topology!=LIE_EXPERT_TOPOLOGY_UNIFIED && topology!=LIE_EXPERT_TOPOLOGY_DISCRETE)
        return fail(e,LIE_UNSUPPORTED,"Unsupported expert streaming memory topology");
    if(topology==LIE_EXPERT_TOPOLOGY_DISCRETE && o->ram_mode==LIE_EXPERT_RAM_AUTO)
        return fail(e,LIE_UNSUPPORTED,"NOT_IMPLEMENTED: automatic RAM expert cache on discrete memory; explicitly select 0 for no retained host tier");
    return LIE_OK;
}
int lie_expert_stream_cli(lie_expert_stream_options *o,int argc,char **argv,int *index,lie_error *e) {
    if(!o || !argv || !index || *index<1 || *index>=argc) {
        (void)fail(e,LIE_INVALID,"Invalid expert streaming argv cursor");return -1;
    }
    const char *key=argv[*index];
    if(!key) {(void)fail(e,LIE_INVALID,"Missing expert streaming argv entry");return -1;}
    if(strncmp(key,"--ssd-streaming",15))return 0;
    uint32_t flag=!strcmp(key,"--ssd-streaming") || !strcmp(key,"--ssd-streaming-cold");
    const char *value=!flag && *index+1<argc?argv[*index+1]:NULL;
    if(lie_expert_stream_option(o,key,value,e)!=LIE_OK)return -1;
    if(!flag)++*index;
    return 1;
}
const char *lie_expert_stream_help(void) {
    return "Expert weights (separate from KV disk checkpoints):\n"
        "  --ssd-streaming [--ssd-streaming-cache-experts N|NGB]\n"
        "  [--ssd-streaming-cold] [--ssd-streaming-preload-experts N]\n"
        "  [--ssd-streaming-full-layers N]\n"
        "  [--ssd-streaming-cache-ram auto|0|NGB] (OPTIONAL / NOT_IMPLEMENTED)\n"
        "GB means 2^30 bytes. Additional RAM retention is not transfer staging.\n"
        "The shared core region lifecycle exists; kernels own no streaming policy.\n"
        "Numerical product region ports: NOT_IMPLEMENTED. Unsupported requests\n"
        "refuse before resident model loading; CPU fixtures are NOT-INFERENCE.";
}
int lie_expert_stream_full_layers_set(const lie_expert_stream_options *o) {return o && (o->specified&LAYERS)!=0;}
const char *lie_expert_stream_ram_implementation(void) {return "NOT_IMPLEMENTED";}
