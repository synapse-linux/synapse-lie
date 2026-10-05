/* SPDX-License-Identifier: MIT */
/* Stable-ID ownership bridge to the separately attributed original Tables
 * translation. Metadata only; every numerical operation remains on GPU. */
#include "lie/cuda_gdn_pending.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_gdn_pending {
    lie_pending_rows *owner;
    lie_pending_rows_options options;
    uint32_t nk,nv;
    uint64_t generation;
    size_t storage_bytes,core_bytes;
    lie_cuda_gdn_tables_args args;
    lie_cuda_gdn_tables_info info;
    lie_cuda_gdn_segment *segments;
    lie_cuda_span *conv_stream,*rec_stream,*conv_layer,*rec_layer;
    int64_t *pointers;
    int32_t *held,*integers;
};
_Static_assert(sizeof(lie_cuda_gdn_pending)%8u==0 && sizeof(lie_cuda_gdn_segment)%8u==0 &&
               sizeof(lie_cuda_span)%8u==0,"Retained GDN tables must be aligned");
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static int loan(const void *p,uint64_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at && !(at%alignment) && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-at;
}
static int overlaps(const void *a,uint64_t n,const void *b,uint64_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return n && m && x<y+m && y<x+n;
}
static int touches(lie_cuda_gdn_pending *p,const void *data,uint64_t bytes) {
    return overlaps(p,p->storage_bytes,data,bytes) || overlaps(p->owner,p->core_bytes,data,bytes);
}
lie_status lie_cuda_gdn_pending_plan(const lie_pending_rows_options *o,uint32_t nk,uint32_t nv,
                                    size_t *out,lie_error *e) {
    size_t core_bytes;lie_status s=lie_pending_rows_plan(o,&core_bytes,e);if(s!=LIE_OK)return s;
    if(!((nk==8u && nv==24u)||(nk==16u && nv==48u)) || o->max_rows>(uint32_t)(INT32_MAX/nv) ||
       (uint64_t)o->max_streams*o->max_rows>INT32_MAX || !loan(out,sizeof(*out),_Alignof(size_t)) ||
       overlaps(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN pending metadata capacity or geometry");
    uint64_t streams=o->max_streams,rows=o->max_rows,layers=o->layers;
    uint64_t bytes=sizeof(lie_cuda_gdn_pending)+streams*sizeof(lie_cuda_gdn_segment)+
        4u*streams*layers*sizeof(lie_cuda_span)+2u*streams*layers*8u+
        (rows+8u*rows+2u*streams+1u+streams*rows)*4u;
    if(bytes>SIZE_MAX)return fail(e,LIE_INVALID,"GDN pending metadata storage overflow");
    *out=(size_t)bytes;return LIE_OK;
}
lie_status lie_cuda_gdn_pending_create(lie_pending_rows *owner,uint32_t nk,uint32_t nv,size_t budget,
                                      lie_cuda_gdn_pending **out,lie_error *e) {
    if(!loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_pending *)) || *out)
        return fail(e,LIE_INVALID,"Invalid GDN pending metadata destination");
    lie_pending_rows_options o;lie_status s=lie_pending_rows_configuration(owner,&o,e);if(s!=LIE_OK)return s;
    size_t core_bytes;s=lie_pending_rows_plan(&o,&core_bytes,e);if(s!=LIE_OK)return s;
    if(overlaps(owner,core_bytes,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"GDN pending destination overlaps core ownership");
    size_t bytes;s=lie_cuda_gdn_pending_plan(&o,nk,nv,&bytes,e);if(s!=LIE_OK)return s;
    if(bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"GDN pending tables exceed metadata budget");
    lie_cuda_gdn_pending *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate retained GDN tables");
    s=lie_pending_rows_hold(owner,e);if(s!=LIE_OK){free(p);return s;}
    p->owner=owner;p->options=o;p->nk=nk;p->nv=nv;p->storage_bytes=bytes;p->core_bytes=core_bytes;
    uint64_t count=(uint64_t)o.max_streams*o.layers;
    p->segments=(lie_cuda_gdn_segment *)(p+1);
    p->conv_stream=(lie_cuda_span *)(p->segments+o.max_streams);
    p->rec_stream=p->conv_stream+count;p->conv_layer=p->rec_stream+count;p->rec_layer=p->conv_layer+count;
    p->pointers=(int64_t *)(p->rec_layer+count);p->held=(int32_t *)(p->pointers+2u*count);
    p->integers=p->held+o.max_rows;*out=p;return LIE_OK;
}
lie_status lie_cuda_gdn_pending_bind(lie_cuda_gdn_pending *p,lie_pending_rows_ticket ticket,
                                    lie_cuda_span states,lie_cuda_gdn_pending_view *out,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing GDN pending metadata owner");
    lie_pending_rows_status status;lie_status s=lie_pending_rows_snapshot(p->owner,&status,e);if(s!=LIE_OK)return s;
    if(status.phase!=LIE_PENDING_ACTIVE || status.layers_attempted || status.cancelled ||
       ticket.generation==p->generation || !loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_pending_view)) ||
       touches(p,out,sizeof(*out)))return fail(e,LIE_INVALID,"GDN pending round cannot bind its tables");
    lie_pending_rows_view view;s=lie_pending_rows_borrow(p->owner,ticket,&view,e);if(s!=LIE_OK)return s;
    uint64_t input_bytes=(uint64_t)view.streams*sizeof(lie_cuda_gdn_pending_state);
    if(states.bytes<input_bytes || !loan(states.data,input_bytes,_Alignof(lie_cuda_gdn_pending_state)) ||
       touches(p,states.data,input_bytes) || overlaps(states.data,input_bytes,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN pending stable-state descriptors");
    const lie_cuda_gdn_pending_state *v=states.data;
    uint64_t metadata=(uint64_t)view.layers*sizeof(lie_cuda_span);
    uint64_t conv_bytes=3u*(2u*p->nk+p->nv)*128u*2u,rec_bytes=(uint64_t)p->nv*128u*128u*4u;
    for(uint32_t i=0;i<view.streams;++i) {
        uint32_t matched=0;
        for(uint32_t j=0;j<view.streams;++j)matched+=(v[i].id==view.segments[j].id);
        if(matched!=1u)return fail(e,LIE_INVALID,"GDN pending stable identity is absent from cohort");
        for(uint32_t j=0;j<i;++j)if(v[i].id==v[j].id)
            return fail(e,LIE_INVALID,"Duplicate GDN pending stable identity");
        lie_cuda_span m[2]={v[i].convolution,v[i].recurrent};
        for(unsigned k=0;k<2;++k) {
            if(m[k].bytes<metadata || !loan(m[k].data,metadata,_Alignof(lie_cuda_span)) ||
               touches(p,m[k].data,metadata) || overlaps(m[k].data,metadata,out,sizeof(*out)))
                return fail(e,LIE_INVALID,"Invalid GDN pending HOST state loans");
            const lie_cuda_span *a=m[k].data;uint64_t need=k?rec_bytes:conv_bytes;
            for(uint32_t li=0;li<view.layers;++li)
                if(a[li].bytes<need || !loan(a[li].data,need,k?4u:2u) ||
                   (uintptr_t)a[li].data>INT64_MAX || touches(p,a[li].data,need) ||
                   overlaps(a[li].data,need,out,sizeof(*out)))
                    return fail(e,LIE_INVALID,"Invalid GDN pending selected device state");
        }
    }
    /* All caller inputs validated before any retained metadata is written.
     * Prior view lifetime ended at acceptance/discard of its generation. */
    uint32_t held=0;
    for(uint32_t i=0;i<view.streams;++i) {
        uint32_t j=0;while(v[j].id!=view.segments[i].id)++j;
        const lie_cuda_span *cs=v[j].convolution.data,*rs=v[j].recurrent.data;
        lie_cuda_span *c=p->conv_stream+(uint64_t)i*view.layers,*r=p->rec_stream+(uint64_t)i*view.layers;
        for(uint32_t li=0;li<view.layers;++li) {
            c[li]=cs[li];r[li]=rs[li];uint64_t at=(uint64_t)li*view.streams+i;
            p->conv_layer[at]=cs[li];p->rec_layer[at]=rs[li];
        }
        const lie_pending_rows_segment *segment=view.segments+i;
        for(uint32_t k=0;k<segment->pending_count;++k)p->held[held+k]=(int32_t)(segment->pending_base+k);
        p->segments[i]=(lie_cuda_gdn_segment){segment->rows,segment->pending_count,
            segment->pending_count?(lie_cuda_span){p->held+held,(uint64_t)segment->pending_count*4u}:(lie_cuda_span){0},
            {c,metadata},{r,metadata}};
        held+=segment->pending_count;
    }
    p->args=(lie_cuda_gdn_tables_args){LIE_CUDA_GDN_TABLES_ABI,sizeof(p->args),view.streams,view.layers,
        p->nk,p->nv,view.preceding_rows,view.current_parity,{p->segments,(uint64_t)view.streams*sizeof(*p->segments)}};
    uint64_t integers=(8u*(uint64_t)p->options.max_rows+2u*p->options.max_streams+1u+
                       (uint64_t)p->options.max_streams*p->options.max_rows)*4u;
    s=lie_cuda_gdn_tables_pack(&p->args,(lie_cuda_span){p->integers,integers},
        (lie_cuda_span){p->pointers,2u*(uint64_t)view.streams*view.layers*8u},&p->info,e);
    if(s!=LIE_OK)return s;
    p->generation=ticket.generation;
    *out=(lie_cuda_gdn_pending_view){&p->args,p->info,{p->integers,p->info.i32_bytes},
        {p->pointers,p->info.i64_bytes},{p->conv_layer,(uint64_t)view.layers*view.streams*sizeof(lie_cuda_span)},
        {p->rec_layer,(uint64_t)view.layers*view.streams*sizeof(lie_cuda_span)}};
    return LIE_OK;
}
lie_status lie_cuda_gdn_pending_close(lie_cuda_gdn_pending **out,lie_error *e) {
    if(!loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_pending *)))return fail(e,LIE_INVALID,"Missing GDN pending handle");
    lie_cuda_gdn_pending *p=*out;if(!p)return LIE_OK;
    lie_pending_rows_status status;lie_status s=lie_pending_rows_snapshot(p->owner,&status,e);if(s!=LIE_OK)return s;
    if(touches(p,out,sizeof(*out)) || (p->generation && status.phase!=LIE_PENDING_IDLE && status.phase!=LIE_PENDING_FAILED))
        return fail(e,LIE_INVALID,"GDN pending tables still have active borrowers");
    s=lie_pending_rows_release(p->owner,e);if(s!=LIE_OK)return s;
    free(p);*out=NULL;return LIE_OK;
}
