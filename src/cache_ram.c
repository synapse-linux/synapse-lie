/* SPDX-License-Identifier: MIT */
#include "lie/cache_ram.h"
#include <stddef.h>
#include <string.h>
lie_cache_ram_budget lie_cache_ram_resolve(uint64_t bytes,uint32_t sessions,
    uint64_t room,bool known) {
    lie_cache_ram_budget b={.status=LIE_CACHE_RAM_WAITING};
    uint64_t copies=UINT64_C(3)*sessions;
    if(!copies||bytes>UINT64_MAX/copies) {
        b.status=LIE_CACHE_RAM_OVERFLOW;return b;
    }
    b.desired_bytes=bytes*copies;
    if(!known){b.status=LIE_CACHE_RAM_UNKNOWN;return b;}
    if(!bytes)return b;
    uint64_t cap=room;
    if(cap>SIZE_MAX)cap=SIZE_MAX;
    b.budget_bytes=b.desired_bytes<cap?b.desired_bytes:cap;
    b.status=b.budget_bytes<b.desired_bytes?LIE_CACHE_RAM_PRESSURE:LIE_CACHE_RAM_SIZED;
    return b;
}
bool lie_cache_ram_parse_mb(const char *s,uint64_t *out) {
    if(!s||!out||!*s)return false;
    if(!strcmp(s,"auto")){*out=LIE_CACHE_RAM_AUTO;return true;}
    if(*s=='+')++s;
    if(!*s)return false;
    uint64_t n=0;
    for(size_t i=0;s[i];++i){
        if(i>20||s[i]<'0'||s[i]>'9'||n>(1048576u-(unsigned)(s[i]-'0'))/10u)return false;
        n=n*10u+(unsigned)(s[i]-'0');
    }
    *out=n*UINT64_C(1048576);return true;
}
const char *lie_cache_ram_status_name(lie_cache_ram_status s) {
    static const char *const names[]={"off","explicit","waiting-for-state",
        "automatic","memory-pressure","memory-unknown","unsupported-state",
        "size-overflow"};
    return (unsigned)s<sizeof(names)/sizeof(names[0])?names[s]:"invalid";
}
