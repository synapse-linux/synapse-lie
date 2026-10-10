/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold capacity.py make_plan/choose/Plan.receipt at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained in
 * third_party/tensorfold-v061-path; bounded C17 contracts are LIE-owned. */
#include "lie/capacity.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static int add(uint64_t a,uint64_t b,uint64_t *out) {if(b>UINT64_MAX-a)return 0;*out=a+b;return 1;}
static lie_status validate(const lie_capacity_options *o,lie_error *e) {
    if(!o || o->abi_version!=LIE_CAPACITY_ABI || o->struct_bytes!=sizeof(*o) ||
       o->explicit_context>1 || o->has_page_room>1 || o->requested_context< -1 ||
       o->requested_context>UINT32_MAX || !o->geometry.bytes_at)
        return fail(e,LIE_INVALID,"Invalid capacity options or geometry");
    if(!o->native_window && o->requested_context<=0)
        return fail(e,LIE_INVALID,"Capacity requires a positive native or requested window");
    return LIE_OK;
}
static lie_status needed(const lie_capacity_geometry *g,uint32_t window,uint64_t *out,uint32_t *slots,lie_error *e) {
    uint64_t n=(uint64_t)window+g->reserve;if(n<g->minimum_slots)n=g->minimum_slots;
    if(n>UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Capacity cache slots exceed uint32 representation");
    lie_status r=g->bytes_at(g->context,n,out,e);if(r==LIE_OK && slots)*slots=(uint32_t)n;return r;
}
static lie_status fit(const lie_capacity_options *o,uint64_t ceiling,uint32_t top,uint32_t *out,lie_error *e) {
    uint64_t startup;if(!add(o->weights.resident,o->weights.staging,&startup))
        return fail(e,LIE_RESOURCE_LIMIT,"Capacity startup estimate overflows");
    uint32_t low=0,high=startup>o->budget_bytes?0:top;
    while(low<high) {
        uint32_t middle=(uint32_t)(((uint64_t)low+high+1)/2);uint64_t bytes,serving;
        lie_status r=needed(&o->geometry,middle,&bytes,NULL,e);if(r!=LIE_OK)return r;
        if(!add(o->weights.resident,bytes,&serving))return fail(e,LIE_RESOURCE_LIMIT,"Capacity serving estimate overflows");
        if(serving<=ceiling)low=middle;else high=middle-1;
    }
    *out=low;return LIE_OK;
}
lie_status lie_capacity_make_plan(const lie_capacity_options *o,lie_capacity_plan *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing capacity plan destination");
    lie_status r=validate(o,e);if(r!=LIE_OK)return r;
    uint32_t target=o->requested_context>0?(uint32_t)o->requested_context:o->native_window;
    uint32_t upper=o->native_window && o->native_window<target?o->native_window:target;
    lie_capacity_plan p={.options=*o,.mapped_tables_resident=-1};
    r=fit(o,o->budget_bytes,upper,&p.fitting,e);if(r!=LIE_OK)return r;
    if(o->weights.mapped && o->has_page_room) {
        if(o->page_room_bytes>=o->weights.mapped) {
            uint64_t ceiling=o->page_room_bytes-o->weights.mapped;if(ceiling>o->budget_bytes)ceiling=o->budget_bytes;
            r=fit(o,ceiling,upper,&p.resident,e);if(r!=LIE_OK)return r;
        }
        if(o->explicit_context)p.mapped_tables_resident=p.resident>0 && p.resident>=upper;
        else if(p.resident) {p.fitting=p.resident;p.mapped_tables_resident=1;}
        else p.mapped_tables_resident=0;
    }
    r=fit(o,o->budget_bytes,o->native_window?o->native_window:target,&p.largest,e);if(r!=LIE_OK)return r;
    *out=p;return LIE_OK;
}
lie_status lie_capacity_choose(const lie_capacity_plan *p,const lie_capacity_peer *peers,uint32_t count,
    uint32_t *window,uint32_t *largest,lie_error *e) {
    if(!p || !window || !largest || window==largest || (!!peers != !!count) || count>256)
        return fail(e,LIE_INVALID,"Invalid capacity selection destinations or rank rows");
    lie_status r=validate(&p->options,e);if(r!=LIE_OK)return r;const lie_capacity_options *o=&p->options;
    uint32_t fitting=p->fitting,biggest=p->largest;
    if(peers) {
        fitting=UINT32_MAX;biggest=UINT32_MAX;
        for(uint32_t i=0;i<count;++i) {
            const lie_capacity_peer *v=peers+i;
            if(v->native_window!=o->native_window || v->requested_context!=o->requested_context || v->explicit_context!=o->explicit_context)
                return fail(e,LIE_INVALID,"Capacity ranks have different native windows or context flags");
            if(v->fitting<fitting)fitting=v->fitting;
            if(v->largest<biggest)biggest=v->largest;
        }
    }
    uint32_t target=o->requested_context>0?(uint32_t)o->requested_context:o->native_window;
    if(o->explicit_context && o->requested_context>0 && o->native_window && (uint64_t)o->requested_context>o->native_window)
        return fail(e,LIE_RESOURCE_LIMIT,"Requested context exceeds the checkpoint native window");
    if(!fitting || (o->explicit_context && o->requested_context>0 && target>fitting)) {
        if(e)snprintf(e->message,sizeof(e->message),"Capacity budget cannot fit context %u; largest fitting requested window is %u",target,fitting);
        return LIE_RESOURCE_LIMIT;
    }
    *window=target<fitting?target:fitting;*largest=biggest;return LIE_OK;
}
lie_status lie_capacity_get_receipt(const lie_capacity_plan *p,uint32_t window,uint32_t largest,lie_capacity_receipt *out,lie_error *e) {
    if(!p || !out || !window)return fail(e,LIE_INVALID,"Invalid capacity receipt window or destination");
    lie_status s=validate(&p->options,e);if(s!=LIE_OK)return s;const lie_capacity_options *o=&p->options;
    lie_capacity_receipt r={.native_window=o->native_window,.explicit_context=o->explicit_context,.context_window=window,
        .largest_window=largest,.resident_window=p->resident,.requested_context=o->requested_context,.budget_bytes=o->budget_bytes,
        .weight_bytes_estimate=o->weights.resident,.loading_bytes_estimate=o->weights.staging,.mapped_table_bytes=o->weights.mapped,
        .mapped_tables_resident=p->mapped_tables_resident};
    s=needed(&o->geometry,window,&r.cache_workspace_bytes_estimate,&r.cache_slots,e);if(s!=LIE_OK)return s;
    uint64_t peak=o->weights.staging>r.cache_workspace_bytes_estimate?o->weights.staging:r.cache_workspace_bytes_estimate;
    if(!add(o->weights.resident,o->weights.staging,&r.startup_peak_bytes_estimate) ||
       !add(o->weights.resident,r.cache_workspace_bytes_estimate,&r.serving_peak_bytes_estimate) ||
       !add(o->weights.resident,peak,&r.total_bytes_estimate) ||
       !add(r.total_bytes_estimate,o->weights.mapped,&r.full_mapped_working_set_bytes_estimate))
        return fail(e,LIE_RESOURCE_LIMIT,"Capacity receipt estimate overflows");
    *out=r;return LIE_OK;
}
