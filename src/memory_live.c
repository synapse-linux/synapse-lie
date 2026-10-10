/* SPDX-License-Identifier: MIT */
/* Capacity policy only, never a CPU model forward. */
#define _GNU_SOURCE
#include "lie/memory_live.h"
#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GIB UINT64_C(1073741824)
static lie_status fail(lie_error *e,lie_status r,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r; }
static int space(unsigned char c) { return c==' ' || c=='\t' || c=='\r' || c=='\n' || c=='\v' || c=='\f'; }
/* ceil of the nearest-even binary64 value of integer total/10. Converting the
 * numerator to double first would double-round beyond2^53. Integer quotient
 * and remainder preserve the original division for the whole uint64 domain. */
static uint64_t tenth(uint64_t total) {
    uint64_t q=total/10u,r=total%10u;
    if(q<(UINT64_C(1)<<50))return q+(r!=0);
    if(q<(UINT64_C(1)<<51))return q+(r>=2);
    if(q<(UINT64_C(1)<<52))return q+(r>=3);
    if(q<(UINT64_C(1)<<53))return q+(r>=6 || (r==5 && (q&1)));
    uint64_t quantum=2;while(q>=(UINT64_C(1)<<53)*quantum)quantum*=2;
    uint64_t low=q&(quantum-1),base=q-low,half=quantum/2;
    return base+(low>half || (low==half && (r || (base&quantum)))?quantum:0);
}
static lie_status reserve(const lie_memory_live_options *o,uint64_t total,uint32_t host,uint64_t *out,lie_error *e) {
    if(!o->has_reserve) {
        uint64_t n=host?total/10u:tenth(total);
        *out=n>4u*GIB?n:4u*GIB;return LIE_OK;
    }
    if(!isfinite(o->reserve_gib) || !(o->reserve_gib>=2.0 && o->reserve_gib<=(double)total/(double)GIB))
        return fail(e,LIE_INVALID,"Memory reserve must be from 2 GiB to the memory domain size");
    double bytes=o->reserve_gib*(double)GIB;
    if(bytes>=18446744073709551616.0)return fail(e,LIE_RESOURCE_LIMIT,"Memory reserve exceeds uint64 byte representation");
    *out=(uint64_t)bytes;return LIE_OK;
}
lie_status lie_memory_live_host_staging(const lie_memory_live_options *o,uint64_t total,uint64_t available,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_MEMORY_LIVE_ABI || o->struct_bytes!=sizeof(*o) || o->has_reserve>1)
        return fail(e,LIE_INVALID,"Invalid host staging reserve options");
    uint64_t bytes=2u*GIB;
    if(o->has_reserve) {lie_status r=reserve(o,total,1,&bytes,e);if(r!=LIE_OK)return r;}
    *out=available>bytes?available-bytes:0;return LIE_OK;
}
lie_status lie_memory_live_calculate(const lie_memory_live_options *o,const lie_memory_live_observation *v,lie_memory_live_result *out,lie_error *e) {
    if(!o || !v || !out || o->abi_version!=LIE_MEMORY_LIVE_ABI || o->struct_bytes!=sizeof(*o) || o->has_reserve>1 ||
       v->host_known>1 || v->integrated>1 || v->allocated_bytes>v->reserved_bytes)
        return fail(e,LIE_INVALID,"Invalid live memory observation or options");
    lie_memory_live_result r={0};lie_status status=reserve(o,v->device_total_bytes,0,&r.device_reserve_bytes,e);if(status!=LIE_OK)return status;
    r.selected_reserve_bytes=r.device_reserve_bytes;
    uint64_t available=v->device_free_bytes;
    if(v->host_known && v->integrated) {
        status=reserve(o,v->host_total_bytes,1,&r.selected_reserve_bytes,e);if(status!=LIE_OK)return status;
        r.uses_host=1;available=v->host_available_bytes;
    }
    r.available_bytes=available>r.selected_reserve_bytes?available-r.selected_reserve_bytes:0;
    uint64_t retained=v->reserved_bytes-v->allocated_bytes;
    if(retained>UINT64_MAX-r.available_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Live memory exceeds uint64 byte representation");
    r.live_bytes=r.available_bytes+retained;*out=r;return LIE_OK;
}
lie_status lie_memory_live_options_parse(const char *value,lie_memory_live_options *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing memory reserve options output");
    lie_memory_live_options o={LIE_MEMORY_LIVE_ABI,sizeof(o),0,0};
    if(!value) { *out=o;return LIE_OK; }
    size_t n=strnlen(value,257);if(n>256)return fail(e,LIE_RESOURCE_LIMIT,"Memory reserve option exceeds 256 bytes");
    size_t start=0;while(start<n && space((unsigned char)value[start]))++start;
    while(n>start && space((unsigned char)value[n-1]))--n;
    if(n==start) { *out=o;return LIE_OK; }
    char normalized[257];size_t copied=0;
    for(size_t i=start;i<n;++i) {
        if(value[i]=='_') {
            if(i==start || i+1==n || value[i-1]<'0' || value[i-1]>'9' || value[i+1]<'0' || value[i+1]>'9')
                return fail(e,LIE_INVALID,"Invalid numeric memory reserve separator");
        } else normalized[copied++]=value[i];
    }
    normalized[copied]=0;value=normalized;start=0;n=copied;
    size_t at=start;if(value[at]=='+' || value[at]=='-')++at;
    size_t digits=0;while(at<n && value[at]>='0' && value[at]<='9') { ++at;++digits; }
    if(at<n && value[at]=='.') { ++at;while(at<n && value[at]>='0' && value[at]<='9') { ++at;++digits; } }
    if(!digits)return fail(e,LIE_INVALID,"Invalid decimal memory reserve in GiB");
    if(at<n && (value[at]=='e' || value[at]=='E')) {
        ++at;if(at<n && (value[at]=='+' || value[at]=='-'))++at;
        size_t first=at;while(at<n && value[at]>='0' && value[at]<='9')++at;
        if(at==first)return fail(e,LIE_INVALID,"Invalid memory reserve exponent");
    }
    if(at!=n)return fail(e,LIE_INVALID,"Invalid decimal memory reserve in GiB");
    char text[257];memcpy(text,value+start,n-start);text[n-start]=0;
    locale_t locale=newlocale(LC_NUMERIC_MASK,"C",(locale_t)0);
    if(!locale)return fail(e,LIE_RESOURCE_LIMIT,"Cannot create numeric memory reserve locale");
    char *end=NULL;o.reserve_gib=strtod_l(text,&end,locale);freelocale(locale);
    if(!end || *end || !isfinite(o.reserve_gib) || o.reserve_gib<2.0)return fail(e,LIE_INVALID,"Invalid memory reserve in GiB");
    o.has_reserve=1;*out=o;return LIE_OK;
}
lie_status lie_memory_live_meminfo(const char *text,size_t bytes,uint64_t *total,uint64_t *available,uint32_t *known,lie_error *e) {
    if((!text && bytes) || !total || !available || !known || total==available)
        return fail(e,LIE_INVALID,"Invalid host memory input or outputs");
    uint64_t t=0,a=0;unsigned seen=0;size_t at=0;
    while(at<bytes) {
        size_t end=at;while(end<bytes && text[end]!='\n')++end;
        size_t pos=at;while(pos<end && space((unsigned char)text[pos]))++pos;
        size_t key=pos;while(pos<end && !space((unsigned char)text[pos]))++pos;
        size_t key_end=pos;while(key_end>key && text[key_end-1]==':')--key_end;
        while(pos<end && space((unsigned char)text[pos]))++pos;
        if(pos==end)goto unknown;
        if(text[pos]=='+')++pos;
        size_t first=pos;uint64_t n=0;
        while(pos<end && !space((unsigned char)text[pos])) {
            if(text[pos]=='_' && pos>first && pos+1<end && text[pos-1]>='0' && text[pos-1]<='9' && text[pos+1]>='0' && text[pos+1]<='9') { ++pos;continue; }
            if(text[pos]<'0' || text[pos]>'9')goto unknown;
            unsigned digit=(unsigned)(text[pos++]-'0');
            if(n>(UINT64_MAX-digit)/10u)return fail(e,LIE_RESOURCE_LIMIT,"Host memory counter exceeds uint64 representation");
            n=n*10u+digit;
        }
        if(pos==first)goto unknown;
        if(n>UINT64_MAX/1024u)return fail(e,LIE_RESOURCE_LIMIT,"Host memory byte counter exceeds uint64 representation");
        if(key_end-key==8 && !memcmp(text+key,"MemTotal",8)) { t=n*1024u;seen|=1; }
        if(key_end-key==12 && !memcmp(text+key,"MemAvailable",12)) { a=n*1024u;seen|=2; }
        at=end<bytes?end+1:end;
    }
    if(seen==3) { *total=t;*available=a;*known=1;return LIE_OK; }
unknown:
    *total=0;*available=0;*known=0;return LIE_OK;
}
