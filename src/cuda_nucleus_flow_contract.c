/* SPDX-License-Identifier: MIT */
#include "cuda_nucleus_flow_internal.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
int lie_nucleus_flow_overlap(lie_cuda_span a,uint64_t na,lie_cuda_span b,uint64_t nb) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return na && nb && x<y+nb && y<x+na;
}
void lie_nucleus_flow_mass_loans(const lie_cuda_nucleus_mass_args *a,const lie_cuda_nucleus_mass_sizes *z,
    lie_cuda_span out[11],uint64_t used[11]) {
    lie_cuda_span s[]={a->logits,a->cast_f32,a->lane_a,a->lane_b,a->scaled,a->row_top,a->top,a->indices,a->mass,a->scratch,a->guard};
    uint64_t n[]={z->pointwise[0].input_bytes,z->pointwise[0].output_bytes,z->pointwise[1].output_bytes,
        z->pointwise[4].output_bytes,z->pointwise[2].output_bytes,z->row_max.values_bytes,z->world_max.values_bytes,
        z->row_max.indices_bytes,z->pointwise[7].output_bytes,z->scratch_bytes,4};
    memcpy(out,s,sizeof(s));memcpy(used,n,sizeof(n));
}
int lie_nucleus_flow_aliases(const lie_cuda_nucleus_flow_options *o,const lie_cuda_nucleus_flow_sizes *z,
    const void *address,uint64_t n) {
    lie_cuda_span probe={(void *)address,n},spans[26];uint64_t bytes[26];
    lie_nucleus_flow_mass_loans(&o->mass,&z->mass,spans,bytes);
    for(uint32_t i=0;i<11;++i)if(lie_nucleus_flow_overlap(probe,n,spans[i],bytes[i]))return 1;
    for(uint32_t f=0;f<2;++f) {
        lie_cuda_nucleus_shares_loans(f?&o->whole_shard:&o->shortlist,&z->shares[f],spans,bytes);
        for(uint32_t i=0;i<26;++i)if(lie_nucleus_flow_overlap(probe,n,spans[i],bytes[i]))return 1;
    }
    return lie_nucleus_flow_overlap(probe,n,o->host_status,4);
}
lie_status lie_cuda_nucleus_flow_plan(const lie_cuda_nucleus_flow_options *o,lie_cuda_nucleus_flow_sizes *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->completion ||
        !o->physical_vocabulary || o->physical_vocabulary>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid original nucleus flow admission");
    lie_cuda_nucleus_flow_sizes z={0};lie_status s=lie_cuda_nucleus_mass_validate(&o->mass,&z.mass,e);if(s!=LIE_OK)return s;
    const lie_cuda_nucleus_shares_args *frames[]={&o->shortlist,&o->whole_shard};
    lie_cuda_span mass[11];uint64_t mass_bytes[11];lie_nucleus_flow_mass_loans(&o->mass,&z.mass,mass,mass_bytes);
    for(uint32_t f=0;f<2;++f) {
        const lie_cuda_nucleus_shares_args *a=frames[f];
        s=lie_cuda_nucleus_shares_validate(a,&z.shares[f],e);if(s!=LIE_OK)return s;
        if(a->count!=(f?o->mass.columns:1024u) || z.shares[f].rows!=o->mass.rows || z.shares[f].width!=o->mass.columns ||
            !same(a->mass,o->mass.mass) || !same(a->ordered.selection.input,o->mass.scaled) ||
            !same(a->ordered.selection.guard,o->mass.guard) || a->ordered.selection.stream!=o->mass.stream ||
            a->reduce_device.multiprocessors!=o->mass.device.multiprocessors ||
            a->reduce_device.max_threads_per_multiprocessor!=o->mass.device.max_threads_per_multiprocessor ||
            a->offset!=o->shortlist.offset || a->offset<0 ||
            (uint64_t)a->offset+o->mass.columns>o->physical_vocabulary)
            return fail(e,LIE_INVALID,"Mismatched original nucleus producer, retry or physical-ID binding");
        lie_cuda_span loans[26];uint64_t bytes[26];lie_cuda_nucleus_shares_loans(a,&z.shares[f],loans,bytes);
        for(uint32_t i=0;i<26;++i)for(uint32_t j=0;j<11;++j)if(lie_nucleus_flow_overlap(loans[i],bytes[i],mass[j],mass_bytes[j])) {
            if((i==0 && same(loans[i],o->mass.scaled)) || (i==12 && same(loans[i],o->mass.mass)) ||
               (i==5 && same(loans[i],o->mass.guard)))continue;
            /* Only GPU roles may reuse dead mass temporaries in queue order.
             * HOST writes are outside that order and cannot overlap any mass role. */
            if(i!=22 && i!=24 && i!=25 && j!=0 && j!=4 && j!=8 && j!=10 &&
                !lie_nucleus_flow_overlap(loans[i],bytes[i],o->mass.mass,z.mass.pointwise[7].output_bytes))continue;
            return fail(e,LIE_INVALID,"Original nucleus shares overwrite a retained producer loan");
        }
    }
    uintptr_t status=(uintptr_t)o->host_status.data;
    if(!status || status%4 || o->host_status.bytes<4 || 4>UINTPTR_MAX-status)
        return fail(e,LIE_INVALID,"Invalid original nucleus checked-status HOST loan");
    /* The status HOST loan is checked separately against every queued role. */
    for(uint32_t j=0;j<11;++j)if(lie_nucleus_flow_overlap(o->host_status,4,mass[j],mass_bytes[j]))
        return fail(e,LIE_INVALID,"Nucleus status aliases a queued mass loan");
    for(uint32_t f=0;f<2;++f) {
        lie_cuda_span spans[26];uint64_t bytes[26];lie_cuda_nucleus_shares_loans(frames[f],&z.shares[f],spans,bytes);
        for(uint32_t i=0;i<26;++i)if(lie_nucleus_flow_overlap(o->host_status,4,spans[i],bytes[i]))
            return fail(e,LIE_INVALID,"Nucleus status aliases a queued shares loan");
    }
    uint64_t owner=(uint64_t)sizeof(lie_cuda_nucleus_flow)+(uint64_t)o->mass.rows*sizeof(lie_nucleus_pick);
    if(owner>SIZE_MAX || owner>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Nucleus flow owner exceeds metadata budget");
    z.owner_bytes=(size_t)owner;
    z.draw=(lie_nucleus_options){.abi_version=1,.struct_bytes=sizeof(z.draw),.max_rows=o->mass.rows,.max_world=1,
        .max_candidates=o->mass.columns>1024?o->mass.columns:1024,.physical_vocabulary=o->physical_vocabulary,
        .metadata_budget_bytes=o->metadata_budget_bytes-z.owner_bytes};
    size_t draw;s=lie_nucleus_plan(&z.draw,&draw,e);if(s!=LIE_OK)return s;
    z.metadata_bytes=z.owner_bytes+draw;*out=z;return LIE_OK;
}
