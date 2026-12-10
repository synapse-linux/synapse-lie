/* SPDX-License-Identifier: MIT */
/* Actual C17 CUDA submission/event/loan ownership; original numerical kernels
 * and their MIT/Apache provenance remain unchanged. No CPU model forward. */
#include "cuda_gdn_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status status,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return status;
}
static int loan(const void *p,uint64_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;return at && !(at%alignment) && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && x<y+m && y<x+n;
}
static int internal(lie_cuda_gdn_cycle *p,const void *data,uint64_t bytes) {
    size_t core=0,binding=0;lie_pending_rows_plan(&p->options,&core,NULL);
    lie_cuda_gdn_pending_plan(&p->options,p->nk,p->nv,&binding,NULL);
    for(unsigned i=0;i<3;++i)if(loan(p->round.table_host[i].data,p->round.table_host[i].bytes,4u) &&
       overlap(p->round.table_host[i].data,p->round.table_host[i].bytes,data,bytes))return 1;
    return overlap(p,sizeof(*p),data,bytes) || overlap(p->core,core,data,bytes) ||
           (p->round.binding && overlap(p->round.binding,binding,data,bytes)) ||
           (p->round.host && overlap(p->round.host,p->layout.sizes.pinned_bytes,data,bytes));
}
static lie_status poison(lie_cuda_gdn_cycle *p,lie_status status,lie_error *e,const char *message) {
    p->round.phase=LIE_GDN_CYCLE_FAILED;
    if(p->round.ticket.generation)lie_pending_rows_cancel(p->core,p->round.ticket,NULL);
    return fail(e,status,message);
}
static lie_status cuda_result(lie_cuda_gdn_cycle *p,cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    return poison(p,LIE_BACKEND_FAILED,e,cudaGetErrorString(code));
}
static lie_status check(lie_cuda_gdn_cycle *p,int failed,lie_pending_rows_status *out,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing GDN cycle owner");
    if(p->factory_active)return fail(e,LIE_INVALID,"GDN Y factory cannot reenter its cycle");
    lie_status r=lie_pending_rows_snapshot(p->core,out,e);if(r!=LIE_OK)return r;
    int device;r=cuda_result(p,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"GDN cycle belongs to another device");
    if(!failed && (p->round.phase==LIE_GDN_CYCLE_FAILED || out->phase==LIE_PENDING_FAILED))
        return fail(e,LIE_BACKEND_FAILED,"GDN cycle owner is poisoned");
    return LIE_OK;
}
static int ticket(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t) {
    return t.owner==p->round.ticket.owner && t.generation && t.generation==p->round.ticket.generation;
}
static lie_cuda_span span(lie_cuda_gdn_cycle *p,unsigned field,uint64_t offset,uint64_t bytes) {
    return bytes?(lie_cuda_span){(char *)p->round.fields.buffers[field].data+offset,bytes}:(lie_cuda_span){0};
}
static int storage_overlap(lie_cuda_gdn_cycle *p,const void *data,uint64_t bytes) {
    if(loan(p->round.temporary_y.data,p->round.temporary_y.bytes,2u) &&
       overlap(p->round.temporary_y.data,p->round.temporary_y.bytes,data,bytes))return 1;
    if(p->arena.data)return overlap(p->arena.data,p->layout.sizes.device_bytes,data,bytes);
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)
        if(loan(p->round.fields.buffers[i].data,p->round.fields.buffers[i].bytes,2u) &&
           overlap(p->round.fields.buffers[i].data,p->round.fields.buffers[i].bytes,data,bytes))return 1;
    return 0;
}
static uint64_t pointer_offset(lie_cuda_gdn_cycle *p) {return (p->layout.i32_bytes+7u)&~UINT64_C(7);}
static int32_t *counts(lie_cuda_gdn_cycle *p) {return p->table_factory.acquire?p->round.host:(int32_t *)((char *)p->round.host+pointer_offset(p)+p->layout.i64_bytes);}
static uint32_t *status_word(lie_cuda_gdn_cycle *p) {return (uint32_t *)(counts(p)+p->options.max_streams);}
static int state_overlap(lie_cuda_gdn_cycle *p,const void *data,uint64_t bytes) {
    const lie_cuda_span *cs=p->round.tables.convolution.data,*rs=p->round.tables.recurrent.data;
    const lie_cuda_span *dst_cs=p->round.destination_convolution.data;
    const lie_cuda_span *dst_rs=p->round.destination_recurrent.data;
    const uint64_t cb=3u*(2u*p->nk+p->nv)*128u*2u,rb=(uint64_t)p->nv*128u*128u*4u;
    if(overlap(dst_cs,p->round.destination_convolution.bytes,data,bytes) ||
       overlap(dst_rs,p->round.destination_recurrent.bytes,data,bytes))return 1;
    for(uint64_t i=0;i<(uint64_t)p->round.tables.info.layers*p->round.tables.info.streams;++i)
        if(overlap(cs[i].data,cb,data,bytes) || overlap(rs[i].data,rb,data,bytes) ||
           (dst_cs && (overlap(dst_cs[i].data,cb,data,bytes) || overlap(dst_rs[i].data,rb,data,bytes))))return 1;
    return 0;
}
static int scalar(lie_cuda_gdn_cycle *p,lie_cuda_span s,int empty) {
    if(!s.data && !s.bytes)return empty;
    if(s.bytes!=4u || !loan(s.data,4u,4u) || internal(p,s.data,4u) ||
       storage_overlap(p,s.data,4u))return 0;
    return !state_overlap(p,s.data,4u);
}
static lie_status create_owner(lie_pending_rows *core,const lie_pending_rows_options *o,
                                uint32_t nk,uint32_t nv,const lie_cuda_gdn_cycle_layout *layout,
                                lie_cuda_span arena,const lie_cuda_gdn_cycle_fields *fields,void *stream,
                                const lie_cuda_gdn_y_factory *factory,
                                const lie_cuda_gdn_table_factory *table_factory,
                                uint64_t metadata_budget,uint64_t pinned_budget,
                                lie_cuda_gdn_cycle **out,lie_error *e) {
    if(layout->sizes.metadata_bytes>metadata_budget || layout->sizes.pinned_bytes>pinned_budget)
        return fail(e,LIE_RESOURCE_LIMIT,"GDN cycle exceeds metadata or pinned budget");
    int device;cudaError_t ce=cudaGetDevice(&device);
    if(ce!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine GDN cycle device");
    lie_cuda_gdn_cycle *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GDN cycle metadata");
    p->core=core;p->options=*o;p->nk=nk;p->nv=nv;p->arena=arena;p->round.fields=*fields;
    if(factory)p->factory=*factory;
    if(table_factory)p->table_factory=*table_factory;
    p->layout=*layout;p->stream=stream;p->device=device;p->round.phase=LIE_GDN_CYCLE_FAILED;
    lie_status r=lie_cuda_gdn_pending_create(core,nk,nv,(size_t)layout->sizes.metadata_bytes,&p->round.binding,e);
    if(r!=LIE_OK){free(p);return r;}
    *out=p;
    r=lie_cuda_gdn_io_prepare(&p->io_launch,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_tree_prepare(&p->tree_launch,e);if(r!=LIE_OK)return r;
    r=lie_cuda_window_shift_prepare(&p->window_launch,e);if(r!=LIE_OK)return r;
    cudaEvent_t event=NULL;r=cuda_result(p,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);p->round.event=event;if(r!=LIE_OK)return r;
    r=cuda_result(p,cudaMallocHost(&p->round.host,(size_t)layout->sizes.pinned_bytes),e);if(r!=LIE_OK)return r;
    memset(p->round.host,0,(size_t)layout->sizes.pinned_bytes);p->round.phase=LIE_GDN_CYCLE_IDLE;return LIE_OK;
}
static int destination(lie_cuda_gdn_cycle **out,void *stream) {
    return loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle *)) && !*out && stream &&
        stream!=(void *)cudaStreamLegacy && stream!=(void *)cudaStreamPerThread;
}
lie_status lie_cuda_gdn_cycle_create(lie_pending_rows *core,uint32_t nk,uint32_t nv,lie_cuda_span arena,
                                    void *stream,uint64_t metadata_budget,uint64_t pinned_budget,
                                    lie_cuda_gdn_cycle **out,lie_error *e) {
    if(!destination(out,stream))return fail(e,LIE_INVALID,"Invalid GDN cycle destination or borrowed stream");
    lie_pending_rows_options o;lie_status r=lie_pending_rows_configuration(core,&o,e);if(r!=LIE_OK)return r;
    lie_pending_rows_status before;r=lie_pending_rows_snapshot(core,&before,e);if(r!=LIE_OK)return r;
    lie_cuda_gdn_cycle_layout layout;r=lie_cuda_gdn_cycle_layout_plan(&o,nk,nv,&layout,e);if(r!=LIE_OK)return r;
    if(before.phase!=LIE_PENDING_IDLE || arena.bytes<layout.sizes.device_bytes ||
       !loan(arena.data,layout.sizes.device_bytes,256u) || overlap(core,before.storage_bytes,out,sizeof(*out)) ||
       overlap(core,before.storage_bytes,arena.data,layout.sizes.device_bytes) ||
       overlap(out,sizeof(*out),arena.data,layout.sizes.device_bytes))
        return fail(e,LIE_INVALID,"Invalid GDN cycle arena or core frontier");
    uint64_t offsets[LIE_GDN_CYCLE_FIELD_COUNT],bytes[LIE_GDN_CYCLE_FIELD_COUNT];
    lie_cuda_gdn_cycle_layout_fields(&layout,&o,offsets,bytes);
    lie_cuda_gdn_cycle_fields fields;
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)
        fields.buffers[i]=(lie_cuda_span){(char *)arena.data+offsets[i],bytes[i]};
    return create_owner(core,&o,nk,nv,&layout,arena,&fields,stream,NULL,NULL,metadata_budget,pinned_budget,out,e);
}
static lie_status create_fields(lie_pending_rows *core,uint32_t nk,uint32_t nv,
                                           const lie_cuda_gdn_cycle_fields *fields,void *stream,
                                           const lie_cuda_gdn_y_factory *factory,
                                           const lie_cuda_gdn_table_factory *table_factory,
                                           uint64_t metadata_budget,uint64_t pinned_budget,
                                           lie_cuda_gdn_cycle **out,lie_error *e) {
    if(!destination(out,stream) || !loan(fields,sizeof(*fields),_Alignof(lie_cuda_gdn_cycle_fields)) ||
       overlap(fields,sizeof(*fields),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN cycle fields destination or descriptor");
    if(factory && (!loan(factory,sizeof(*factory),_Alignof(lie_cuda_gdn_y_factory)) ||
       factory->abi_version!=LIE_CUDA_GDN_Y_FACTORY_ABI || factory->struct_bytes!=sizeof(*factory) ||
       !factory->acquire || !factory->retire || overlap(factory,sizeof(*factory),out,sizeof(*out))))
       return fail(e,LIE_INVALID,"Invalid original GDN Y factory descriptor");
    if(table_factory && (!factory || !loan(table_factory,sizeof(*table_factory),_Alignof(lie_cuda_gdn_table_factory)) ||
       table_factory->abi_version!=LIE_CUDA_GDN_TABLE_FACTORY_ABI || table_factory->struct_bytes!=sizeof(*table_factory) ||
       !table_factory->acquire || !table_factory->retire_host || !table_factory->retire_device ||
       overlap(table_factory,sizeof(*table_factory),out,sizeof(*out))))
        return fail(e,LIE_INVALID,"Invalid original GDN table factory descriptor");
    lie_pending_rows_options o;lie_status r=lie_pending_rows_configuration(core,&o,e);if(r!=LIE_OK)return r;
    lie_pending_rows_status before;r=lie_pending_rows_snapshot(core,&before,e);if(r!=LIE_OK)return r;
    lie_cuda_gdn_cycle_layout layout;r=lie_cuda_gdn_cycle_layout_plan(&o,nk,nv,&layout,e);if(r!=LIE_OK)return r;
    if(table_factory)layout.sizes.pinned_bytes=4u*(uint64_t)o.max_streams+4u;
    if(before.phase!=LIE_PENDING_IDLE || overlap(core,before.storage_bytes,out,sizeof(*out)) ||
       overlap(core,before.storage_bytes,fields,sizeof(*fields)) ||
       (factory && overlap(core,before.storage_bytes,factory,sizeof(*factory))) ||
       (table_factory && overlap(core,before.storage_bytes,table_factory,sizeof(*table_factory))))
        return fail(e,LIE_INVALID,"Invalid GDN cycle fields core frontier");
    uint64_t offsets[LIE_GDN_CYCLE_FIELD_COUNT],bytes[LIE_GDN_CYCLE_FIELD_COUNT];
    const size_t alignment[]={16u,16u,2u,4u,4u,2u,2u,2u,16u,4u,8u,4u};
    lie_cuda_gdn_cycle_layout_fields(&layout,&o,offsets,bytes);
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        lie_cuda_span a=fields->buffers[i];
        if((factory && i==LIE_GDN_CYCLE_Y) || (table_factory && i>=LIE_GDN_CYCLE_INTEGERS)) {
            if(a.data || a.bytes)return fail(e,LIE_INVALID,"Original GDN factory requires absent fixed transient fields");
            continue;
        }
        if(a.bytes<bytes[i] || !loan(a.data,a.bytes,alignment[i]) ||
           overlap(core,before.storage_bytes,a.data,a.bytes) || overlap(out,sizeof(*out),a.data,a.bytes) ||
           overlap(fields,sizeof(*fields),a.data,a.bytes) ||
           (factory && overlap(factory,sizeof(*factory),a.data,a.bytes)) ||
           (table_factory && overlap(table_factory,sizeof(*table_factory),a.data,a.bytes)))
            return fail(e,LIE_INVALID,"Invalid GDN cycle complete field loan");
        for(unsigned j=0;j<i;++j)
            if(overlap(a.data,a.bytes,fields->buffers[j].data,fields->buffers[j].bytes))
                return fail(e,LIE_INVALID,"GDN cycle separate field loans overlap");
    }
    return create_owner(core,&o,nk,nv,&layout,(lie_cuda_span){0},fields,stream,
                        factory,table_factory,metadata_budget,pinned_budget,out,e);
}
lie_status lie_cuda_gdn_cycle_create_fields(lie_pending_rows *core,uint32_t nk,uint32_t nv,
                                           const lie_cuda_gdn_cycle_fields *fields,void *stream,
                                           uint64_t metadata_budget,uint64_t pinned_budget,
                                           lie_cuda_gdn_cycle **out,lie_error *e) {
    return create_fields(core,nk,nv,fields,stream,NULL,NULL,metadata_budget,pinned_budget,out,e);
}
lie_status lie_cuda_gdn_cycle_create_factory(lie_pending_rows *core,uint32_t nk,uint32_t nv,
                                            const lie_cuda_gdn_cycle_fields *fields,const lie_cuda_gdn_y_factory *factory,
                                            void *stream,uint64_t metadata_budget,uint64_t pinned_budget,
                                            lie_cuda_gdn_cycle **out,lie_error *e) {
    if(!factory)return fail(e,LIE_INVALID,"Missing original GDN Y factory");
    return create_fields(core,nk,nv,fields,stream,factory,NULL,metadata_budget,pinned_budget,out,e);
}
lie_status lie_cuda_gdn_cycle_create_factories(lie_pending_rows *core,uint32_t nk,uint32_t nv,
    const lie_cuda_gdn_cycle_fields *fields,const lie_cuda_gdn_y_factory *y,const lie_cuda_gdn_table_factory *tables,
    void *stream,uint64_t metadata,uint64_t pinned,lie_cuda_gdn_cycle **out,lie_error *e) {
    if(!y || !tables)return fail(e,LIE_INVALID,"Missing original GDN factories");
    return create_fields(core,nk,nv,fields,stream,y,tables,metadata,pinned,out,e);
}
static lie_status upload_table(lie_cuda_gdn_cycle *p,unsigned field,lie_cuda_span source,lie_error *e) {
    unsigned slot=field-LIE_GDN_CYCLE_INTEGERS;
    lie_cuda_span host={0},device={0};
    p->factory_active=1;
    lie_status r=p->table_factory.acquire(p->table_factory.context,(lie_cuda_gdn_cycle_field)field,source.bytes,&host,&device,e);
    p->factory_active=0;
    if(r==LIE_OK) {
        size_t align=field==LIE_GDN_CYCLE_POINTERS?8u:4u;
        if(host.bytes!=source.bytes || device.bytes!=source.bytes ||
           !loan(host.data,host.bytes,align) || !loan(device.data,device.bytes,align) ||
           overlap(host.data,host.bytes,device.data,device.bytes) ||
           internal(p,host.data,host.bytes) || internal(p,device.data,device.bytes) ||
           storage_overlap(p,host.data,host.bytes) || storage_overlap(p,device.data,device.bytes) ||
           state_overlap(p,host.data,host.bytes) || state_overlap(p,device.data,device.bytes))
            r=fail(e,LIE_BACKEND_FAILED,"Invalid exact original GDN table factory loans");
    }
    /* Retain even malformed partial loans for the provider's checked retirement
     * after a real failure drain. Never write/upload an unvalidated HOST loan. */
    p->round.table_host[slot]=host;p->round.fields.buffers[field]=device;
    if(r!=LIE_OK)return poison(p,r==LIE_INVALID?LIE_BACKEND_FAILED:r,e,"Cannot acquire original GDN round tables");
    memcpy(host.data,source.data,(size_t)source.bytes);
    return cuda_result(p,cudaMemcpyAsync(device.data,host.data,(size_t)source.bytes,cudaMemcpyHostToDevice,p->stream),e);
}
static lie_status retire_table_hosts(lie_cuda_gdn_cycle *p,lie_error *e) {
    if(!p->table_factory.acquire)return LIE_OK;
    for(unsigned i=0;i<3;++i)if(p->round.table_host[i].data) {
        p->factory_active=1;
        lie_status r=p->table_factory.retire_host(p->table_factory.context,(lie_cuda_gdn_cycle_field)(LIE_GDN_CYCLE_INTEGERS+i),p->round.table_host[i],e);
        p->factory_active=0;
        if(r!=LIE_OK)return poison(p,r==LIE_INVALID?LIE_BACKEND_FAILED:r,e,"Cannot retire completed original GDN pinned tables");
        p->round.table_host[i]=(lie_cuda_span){0};
    }
    return LIE_OK;
}
static lie_status retire_tables(lie_cuda_gdn_cycle *p,lie_error *e) {
    lie_status r=retire_table_hosts(p,e);if(r!=LIE_OK || !p->table_factory.acquire)return r;
    for(unsigned i=LIE_GDN_CYCLE_FIELD_COUNT;i-->LIE_GDN_CYCLE_INTEGERS;)if(p->round.fields.buffers[i].data) {
        p->factory_active=1;r=p->table_factory.retire_device(p->table_factory.context,(lie_cuda_gdn_cycle_field)i,p->round.fields.buffers[i],e);p->factory_active=0;
        if(r!=LIE_OK)return poison(p,r==LIE_INVALID?LIE_BACKEND_FAILED:r,e,"Cannot retire completed original GDN DEVICE tables");
        p->round.fields.buffers[i]=(lie_cuda_span){0};
    }
    return LIE_OK;
}
static lie_status begin(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_cuda_span states,
    lie_cuda_span destination_convolution,lie_cuda_span destination_recurrent,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(p->round.phase!=LIE_GDN_CYCLE_IDLE || s.phase!=LIE_PENDING_ACTIVE || s.layers_attempted || s.cancelled ||
       t.owner!=p->core || t.generation!=s.generation)
        return fail(e,LIE_INVALID,"GDN cycle cannot bind this core cohort");
    uint64_t bytes=(uint64_t)s.streams*sizeof(lie_cuda_gdn_pending_state),meta=(uint64_t)p->options.layers*sizeof(lie_cuda_span);
    if(states.bytes<bytes || !loan(states.data,bytes,_Alignof(lie_cuda_gdn_pending_state)) || internal(p,states.data,bytes) ||
       storage_overlap(p,states.data,bytes))
        return fail(e,LIE_INVALID,"Invalid GDN cycle HOST state descriptors");
    const lie_cuda_gdn_pending_state *v=states.data;
    for(uint32_t i=0;i<s.streams;++i)for(unsigned k=0;k<2;++k) {
        lie_cuda_span m=k?v[i].recurrent:v[i].convolution;
        if(m.bytes<meta || !loan(m.data,meta,_Alignof(lie_cuda_span)) || internal(p,m.data,meta) ||
           storage_overlap(p,m.data,meta))
            return fail(e,LIE_INVALID,"Invalid GDN cycle HOST layer loans");
        const lie_cuda_span *a=m.data;uint64_t need=k?(uint64_t)p->nv*128u*128u*4u:3u*(2u*p->nk+p->nv)*128u*2u;
        for(uint32_t li=0;li<p->options.layers;++li)
            if(a[li].bytes<need || !loan(a[li].data,need,k?4u:2u) || internal(p,a[li].data,need) ||
               storage_overlap(p,a[li].data,need))
                return fail(e,LIE_INVALID,"GDN cycle state overlaps retained arena or metadata");
    }
    uint64_t count=(uint64_t)s.streams*p->options.layers;
    uint64_t cb=3u*(2u*p->nk+p->nv)*128u*2u,rb=(uint64_t)p->nv*128u*128u*4u;
    for(uint64_t i=0;i<count;++i) {
        uint32_t si=(uint32_t)(i/p->options.layers),li=(uint32_t)(i%p->options.layers);
        const lie_cuda_span *cs=v[si].convolution.data,*rs=v[si].recurrent.data;
        if(overlap(cs[li].data,cb,rs[li].data,rb))return fail(e,LIE_INVALID,"GDN cycle state roles overlap");
        for(uint64_t j=0;j<i;++j) {
            uint32_t sj=(uint32_t)(j/p->options.layers),lj=(uint32_t)(j%p->options.layers);
            const lie_cuda_span *c=v[sj].convolution.data,*rstate=v[sj].recurrent.data;
            if(overlap(cs[li].data,cb,c[lj].data,cb) || overlap(cs[li].data,cb,rstate[lj].data,rb) ||
               overlap(rs[li].data,rb,c[lj].data,cb) || overlap(rs[li].data,rb,rstate[lj].data,rb))
                return fail(e,LIE_INVALID,"GDN cycle contexts or layers share mutable committed state");
        }
    }
    if(destination_convolution.data) {
        const uint64_t extent=count*sizeof(lie_cuda_span);
        const lie_cuda_span *dst_cs=destination_convolution.data,*dst_rs=destination_recurrent.data;
        if(p->table_factory.acquire || s.rows!=s.streams || s.pending_streams ||
           destination_convolution.bytes!=extent || destination_recurrent.bytes!=extent ||
           !loan(dst_cs,extent,_Alignof(lie_cuda_span)) || !loan(dst_rs,extent,_Alignof(lie_cuda_span)) ||
           overlap(dst_cs,extent,dst_rs,extent) ||
           overlap(dst_cs,extent,states.data,bytes) || overlap(dst_rs,extent,states.data,bytes) ||
           internal(p,dst_cs,extent) || internal(p,dst_rs,extent) ||
           storage_overlap(p,dst_cs,extent) || storage_overlap(p,dst_rs,extent))
            return fail(e,LIE_INVALID,"Paired GDN cycle requires single-token streams with disjoint destination metadata and no replay");
        for(uint32_t i=0;i<s.streams;++i)
            if(overlap(dst_cs,extent,v[i].convolution.data,meta) ||
               overlap(dst_cs,extent,v[i].recurrent.data,meta) ||
               overlap(dst_rs,extent,v[i].convolution.data,meta) ||
               overlap(dst_rs,extent,v[i].recurrent.data,meta))
                return fail(e,LIE_INVALID,"Paired GDN destination metadata aliases source metadata");
        for(uint64_t i=0;i<count;++i) {
            const lie_cuda_span c=dst_cs[i],rstate=dst_rs[i];
            if(c.bytes<cb || rstate.bytes<rb || !loan(c.data,cb,2u) || !loan(rstate.data,rb,16u) ||
               internal(p,c.data,cb) || internal(p,rstate.data,rb) ||
               storage_overlap(p,c.data,cb) || storage_overlap(p,rstate.data,rb) ||
               overlap(c.data,cb,states.data,bytes) || overlap(rstate.data,rb,states.data,bytes) ||
               overlap(c.data,cb,dst_cs,extent) || overlap(c.data,cb,dst_rs,extent) ||
               overlap(rstate.data,rb,dst_cs,extent) || overlap(rstate.data,rb,dst_rs,extent) ||
               overlap(c.data,cb,rstate.data,rb))
                return fail(e,LIE_INVALID,"Invalid paired GDN destination bank");
            for(uint64_t j=0;j<count;++j) {
                const lie_cuda_gdn_pending_state *input=&v[j% s.streams];
                const lie_cuda_span *src_cs=input->convolution.data,*src_rs=input->recurrent.data;
                const uint64_t layer_index=j/s.streams;
                if(overlap(c.data,cb,src_cs[layer_index].data,cb) ||
                   overlap(c.data,cb,src_rs[layer_index].data,rb) ||
                   overlap(rstate.data,rb,src_cs[layer_index].data,cb) ||
                   overlap(rstate.data,rb,src_rs[layer_index].data,rb) ||
                   overlap(c.data,cb,src_cs,meta) || overlap(c.data,cb,src_rs,meta) ||
                   overlap(rstate.data,rb,src_cs,meta) || overlap(rstate.data,rb,src_rs,meta))
                    return fail(e,LIE_INVALID,"Paired GDN destination aliases selected state");
                if(j<i && (overlap(c.data,cb,dst_cs[j].data,cb) ||
                   overlap(c.data,cb,dst_rs[j].data,rb) ||
                   overlap(rstate.data,rb,dst_cs[j].data,cb) ||
                   overlap(rstate.data,rb,dst_rs[j].data,rb)))
                    return fail(e,LIE_INVALID,"Paired GDN destination banks overlap");
            }
        }
    }
    r=lie_cuda_gdn_pending_bind(p->round.binding,t,states,&p->round.tables,e);if(r!=LIE_OK)return r;
    p->round.destination_convolution=destination_convolution;
    p->round.destination_recurrent=destination_recurrent;
    p->round.paired=destination_recurrent.data!=NULL;
    p->round.ticket=t;p->round.phase=LIE_GDN_CYCLE_ACTIVE;p->round.same_guard=1;p->round.common_guard=(lie_cuda_span){0};
    p->round.convolution_attempted=0;
    if(p->table_factory.acquire) {
        r=upload_table(p,LIE_GDN_CYCLE_INTEGERS,p->round.tables.integers,e);if(r!=LIE_OK)return r;
        return upload_table(p,LIE_GDN_CYCLE_POINTERS,p->round.tables.pointers,e);
    }
    memcpy(p->round.host,p->round.tables.integers.data,(size_t)p->round.tables.integers.bytes);
    uint64_t pointer_bytes=p->round.tables.pointers.bytes;
    char *pointer_host=(char *)p->round.host+pointer_offset(p);
    memcpy(pointer_host,p->round.tables.pointers.data,(size_t)pointer_bytes);
    if(destination_convolution.data) {
        uint64_t *destination=(uint64_t *)(pointer_host+pointer_bytes);
        const lie_cuda_span *cs=destination_convolution.data,*rs=destination_recurrent.data;
        for(uint64_t i=0;i<count;++i) {
            destination[i]=(uintptr_t)cs[i].data;
            destination[count+i]=(uintptr_t)rs[i].data;
        }
        pointer_bytes+=2u*count*sizeof(*destination);
    }
    r=cuda_result(p,cudaMemcpyAsync(span(p,LIE_GDN_CYCLE_INTEGERS,0,p->round.tables.integers.bytes).data,p->round.host,
        (size_t)p->round.tables.integers.bytes,cudaMemcpyHostToDevice,p->stream),e);if(r!=LIE_OK)return r;
    return cuda_result(p,cudaMemcpyAsync(span(p,LIE_GDN_CYCLE_POINTERS,0,pointer_bytes).data,
        pointer_host,(size_t)pointer_bytes,cudaMemcpyHostToDevice,p->stream),e);
}
lie_status lie_cuda_gdn_cycle_begin(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_cuda_span states,lie_error *e) {
    return begin(p,t,states,(lie_cuda_span){0},(lie_cuda_span){0},e);
}
lie_status lie_cuda_gdn_cycle_begin_paired(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_cuda_span states,
    lie_cuda_span destination_convolution,lie_cuda_span destination_recurrent,lie_error *e) {
    if(!destination_convolution.data || !destination_recurrent.data)
        return fail(e,LIE_INVALID,"Missing paired GDN destination banks");
    return begin(p,t,states,destination_convolution,destination_recurrent,e);
}
static lie_status layer(lie_cuda_gdn_cycle *p,uint32_t li,const lie_cuda_gdn_cycle_weights *w,
                        lie_cuda_gdn_round_args *out,lie_error *e) {
    if(!loan(w,sizeof(*w),_Alignof(lie_cuda_gdn_cycle_weights)) || internal(p,w,sizeof(*w)) ||
       storage_overlap(p,w,sizeof(*w)) || state_overlap(p,w,sizeof(*w)) ||
       overlap(w,sizeof(*w),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN cycle HOST weight descriptor");
    const lie_cuda_gdn_tables_info *info=&p->round.tables.info;
    uint32_t rows=info->rows,n=info->streams;uint64_t index=(uint64_t)info->current_parity*p->options.layers+li;
    lie_cuda_gdn_round_args a={.abi_version=LIE_CUDA_GDN_ROUND_ABI,.struct_bytes=sizeof(a)};
    a.front=(lie_cuda_gdn_io_args){.abi_version=1,.struct_bytes=sizeof(a.front),.kind=LIE_GDN_IO_FRONT,.rows=rows,
        .streams=n,.nk=p->nk,.nv=p->nv,.launch=p->io_launch,.stream=p->stream,.convention=w->convention};
    a.back=(lie_cuda_gdn_io_args){.abi_version=1,.struct_bytes=sizeof(a.back),.kind=LIE_GDN_IO_BACK,.rows=rows,
        .nk=p->nk,.nv=p->nv,.epsilon=w->epsilon,.launch=p->io_launch,.stream=p->stream,.convention=w->convention};
    a.tree=(lie_cuda_gdn_tree_args){.abi_version=1,.struct_bytes=sizeof(a.tree),.nodes=rows,.streams=n,
        .max_rows=info->max_rows,.hk=p->nk,.hv=p->nv,.dv=128,.key_type=LIE_GDN_TREE_F32,.table_mode=1,
        .launch=p->tree_launch,.stream=p->stream,.convention=w->convention};
    a.tree.save_final=p->round.paired;
    if(info->folds) {a.tree.pending_nodes=p->round.tables.args->saved_nodes;a.tree.pending_width=info->width;
        a.tree.pending_row_stride=info->width;a.tree.pending_count_stride=1;}
    lie_cuda_gdn_io_sizes f,b;lie_cuda_gdn_tree_sizes z;
    lie_status r=lie_cuda_gdn_io_layout(&a.front,&f,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_io_layout(&a.back,&b,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_tree_layout(&a.tree,&z,e);if(r!=LIE_OK)return r;
    lie_cuda_span weights[]={w->conv_w,w->a_log,w->dt_bias,w->norm_w};
    uint64_t used[]={f.bytes[LIE_GDN_IO_CONV_W],f.bytes[LIE_GDN_IO_A_LOG],f.bytes[LIE_GDN_IO_DT_BIAS],b.bytes[LIE_GDN_IO_NORM_W]};
    for(unsigned i=0;i<4;++i)
        if(!loan(weights[i].data,used[i],i==0 || i==3?2u:4u) || internal(p,weights[i].data,used[i]) ||
           storage_overlap(p,weights[i].data,used[i]) ||
           state_overlap(p,weights[i].data,used[i]) || overlap(out,sizeof(*out),weights[i].data,used[i]))
            return fail(e,LIE_INVALID,"GDN cycle weights overlap retained arena or metadata");
    lie_cuda_span *fp=a.front.buffers,*bp=a.back.buffers,*tp=a.tree.buffers;
    fp[LIE_GDN_IO_P]=span(p,LIE_GDN_CYCLE_PROJECTION,(uint64_t)li*p->layout.projection_bytes,f.bytes[LIE_GDN_IO_P]);
    fp[LIE_GDN_IO_CONV_TABLE]=span(p,LIE_GDN_CYCLE_POINTERS,(info->conv+(uint64_t)li*n)*8u,f.bytes[LIE_GDN_IO_CONV_TABLE]);
    fp[LIE_GDN_IO_SID]=span(p,LIE_GDN_CYCLE_INTEGERS,info->sid*4u,f.bytes[LIE_GDN_IO_SID]);
    fp[LIE_GDN_IO_WINDOWS]=span(p,LIE_GDN_CYCLE_INTEGERS,info->windows*4u,f.bytes[LIE_GDN_IO_WINDOWS]);
    fp[LIE_GDN_IO_CONV_W]=w->conv_w;fp[LIE_GDN_IO_A_LOG]=w->a_log;fp[LIE_GDN_IO_DT_BIAS]=w->dt_bias;
    uint64_t offsets[]={0,index*p->layout.key_bytes,index*p->layout.value_bytes,
        index*p->layout.gate_bytes,index*p->layout.gate_bytes};
    for(unsigned i=0;i<5;++i)tp[LIE_GDN_TREE_Q+i]=fp[LIE_GDN_IO_Q+i]=span(p,i,offsets[i],f.bytes[LIE_GDN_IO_Q+i]);
    tp[LIE_GDN_TREE_TABLE]=span(p,LIE_GDN_CYCLE_POINTERS,(info->state+(uint64_t)li*n)*8u,z.bytes[LIE_GDN_TREE_TABLE]);
    tp[LIE_GDN_TREE_STARTS]=span(p,LIE_GDN_CYCLE_INTEGERS,info->starts*4u,z.bytes[LIE_GDN_TREE_STARTS]);
    tp[LIE_GDN_TREE_PLAN]=span(p,LIE_GDN_CYCLE_INTEGERS,info->plan*4u,z.bytes[LIE_GDN_TREE_PLAN]);
    bp[LIE_GDN_IO_P]=fp[LIE_GDN_IO_P];
    bp[LIE_GDN_IO_Y]=tp[LIE_GDN_TREE_Y]=p->factory.acquire?(lie_cuda_span){0}:span(p,LIE_GDN_CYCLE_Y,0,z.bytes[LIE_GDN_TREE_Y]);
    bp[LIE_GDN_IO_NORM_W]=w->norm_w;bp[LIE_GDN_IO_OUT]=span(p,LIE_GDN_CYCLE_OUT,0,b.bytes[LIE_GDN_IO_OUT]);
    bp[LIE_GDN_IO_XS]=span(p,LIE_GDN_CYCLE_XS,0,b.bytes[LIE_GDN_IO_XS]);
    if(info->folds) {
        uint64_t old=(uint64_t)(1u-info->current_parity)*p->options.layers+li;
        uint64_t saved[]={old*p->layout.key_bytes,old*p->layout.value_bytes,
            old*p->layout.gate_bytes,old*p->layout.gate_bytes};
        for(unsigned i=0;i<4;++i)tp[LIE_GDN_TREE_PENDING_K+i]=span(p,LIE_GDN_CYCLE_K+i,saved[i],z.bytes[LIE_GDN_TREE_PENDING_K+i]);
        tp[LIE_GDN_TREE_PENDING_ROWS]=span(p,LIE_GDN_CYCLE_INTEGERS,info->held*4u,z.bytes[LIE_GDN_TREE_PENDING_ROWS]);
        tp[LIE_GDN_TREE_PENDING_COUNTS]=span(p,LIE_GDN_CYCLE_INTEGERS,info->counts*4u,z.bytes[LIE_GDN_TREE_PENDING_COUNTS]);
    }
    a.front.conv_loans=(lie_cuda_span){(lie_cuda_span *)p->round.tables.convolution.data+(uint64_t)li*n,(uint64_t)n*sizeof(lie_cuda_span)};
    a.tree.state_loans=(lie_cuda_span){(lie_cuda_span *)p->round.tables.recurrent.data+(uint64_t)li*n,(uint64_t)n*sizeof(lie_cuda_span)};
    if(a.tree.save_final) {
        const uint64_t destinations=p->round.tables.pointers.bytes+(uint64_t)info->layers*n*8u;
        tp[LIE_GDN_TREE_FINAL_TABLE]=span(p,LIE_GDN_CYCLE_POINTERS,
            destinations+(uint64_t)li*n*8u,z.bytes[LIE_GDN_TREE_FINAL_TABLE]);
        a.tree.final_loans=(lie_cuda_span){(lie_cuda_span *)p->round.destination_recurrent.data+(uint64_t)li*n,
                                         (uint64_t)n*sizeof(lie_cuda_span)};
    }
    r=p->factory.acquire?lie_cuda_gdn_round_factory_validate(&a,e):lie_cuda_gdn_round_validate(&a,e);
    if(r==LIE_OK)*out=a;
    return r;
}
static lie_status inspect_layer(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t li,
    const lie_cuda_gdn_cycle_weights *w,lie_cuda_gdn_round_args *out,uint32_t next_only,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_ACTIVE || s.phase!=LIE_PENDING_ACTIVE ||
       (next_only&&li!=s.layers_attempted) || li>=p->options.layers || !loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_round_args)) ||
       internal(p,out,sizeof(*out)) || storage_overlap(p,out,sizeof(*out)) ||
       state_overlap(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN cycle layer loan");
    if(s.cancelled)return fail(e,LIE_CANCELLED,"GDN cycle was cancelled");
    return layer(p,li,w,out,e);
}
lie_status lie_cuda_gdn_cycle_layer(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t li,
    const lie_cuda_gdn_cycle_weights *w,lie_cuda_gdn_round_args *out,lie_error *e) {
    return inspect_layer(p,t,li,w,out,1u,e);
}
lie_status lie_cuda_gdn_cycle_layer_inspect(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t li,
    const lie_cuda_gdn_cycle_weights *w,lie_cuda_gdn_round_args *out,lie_error *e) {
    return inspect_layer(p,t,li,w,out,0u,e);
}
lie_status lie_cuda_gdn_cycle_outer_validate(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,
    const lie_cuda_span *spans,uint32_t count,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    uint64_t bytes=(uint64_t)count*sizeof(*spans);
    if(!ticket(p,t)||p->round.phase!=LIE_GDN_CYCLE_ACTIVE||s.phase!=LIE_PENDING_ACTIVE||
       !count||count>256u||!loan(spans,bytes,_Alignof(lie_cuda_span))||
       internal(p,spans,bytes)||storage_overlap(p,spans,bytes)||state_overlap(p,spans,bytes))
        return fail(e,LIE_INVALID,"Invalid GDN cycle enclosing operand descriptor");
    if(s.cancelled)return fail(e,LIE_CANCELLED,"GDN cycle was cancelled");
    for(uint32_t i=0;i<count;++i) {
        if(!spans[i].data&&!spans[i].bytes)continue;
        if(!spans[i].bytes||!loan(spans[i].data,spans[i].bytes,1u)||
           internal(p,spans[i].data,spans[i].bytes)||
           storage_overlap(p,spans[i].data,spans[i].bytes)||
           state_overlap(p,spans[i].data,spans[i].bytes))
            return fail(e,LIE_INVALID,"Enclosing operand overlaps a retained GDN cycle loan");
    }
    return LIE_OK;
}
static int exact(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
static lie_status retire_y(lie_cuda_gdn_cycle *p,lie_error *e) {
    p->factory_active=1;lie_status r=p->factory.retire(p->factory.context,p->round.temporary_y,e);p->factory_active=0;
    if(r==LIE_OK)p->round.temporary_y=(lie_cuda_span){0};
    return r;
}
static lie_status factory_run(lie_cuda_gdn_cycle *p,const lie_cuda_gdn_round_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=guard.data?lie_cuda_gdn_io_guard_enqueue(&a->front,guard,e):lie_cuda_gdn_io_enqueue(&a->front,e);
    if(r!=LIE_OK)return r;
    uint64_t bytes=(uint64_t)a->front.rows*p->nv*128u*2u;
    p->factory_active=1;r=p->factory.acquire(p->factory.context,bytes,&p->round.temporary_y,e);p->factory_active=0;
    if(r!=LIE_OK)return r;
    lie_cuda_span y=p->round.temporary_y;
    if(y.bytes<bytes || !loan(y.data,y.bytes,2u) || internal(p,y.data,y.bytes) || state_overlap(p,y.data,y.bytes) ||
       overlap(y.data,y.bytes,a,sizeof(*a)) || overlap(y.data,y.bytes,guard.data,guard.bytes))
        return fail(e,LIE_INVALID,"Invalid original GDN factory Y loan");
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)
        if(overlap(y.data,y.bytes,p->round.fields.buffers[i].data,p->round.fields.buffers[i].bytes))
            return fail(e,LIE_INVALID,"Original GDN factory Y overlaps a complete retained field");
    for(unsigned i=0;i<LIE_GDN_IO_BUFFER_COUNT;++i)
        if(overlap(y.data,y.bytes,a->front.buffers[i].data,a->front.buffers[i].bytes) ||
           overlap(y.data,y.bytes,a->back.buffers[i].data,a->back.buffers[i].bytes))
            return fail(e,LIE_INVALID,"Original GDN factory Y overlaps a complete stage loan");
    lie_cuda_gdn_round_args full=*a;
    full.tree.buffers[LIE_GDN_TREE_Y]=full.back.buffers[LIE_GDN_IO_Y]=(lie_cuda_span){y.data,bytes};
    r=guard.data?lie_cuda_gdn_round_guard_validate(&full,guard,e):lie_cuda_gdn_round_validate(&full,e);if(r!=LIE_OK)return r;
    r=guard.data?lie_cuda_gdn_tree_guard_enqueue(&full.tree,guard,e):lie_cuda_gdn_tree_enqueue(&full.tree,e);if(r!=LIE_OK)return r;
    r=guard.data?lie_cuda_gdn_io_guard_enqueue(&full.back,guard,e):lie_cuda_gdn_io_enqueue(&full.back,e);if(r!=LIE_OK)return r;
    return retire_y(p,e);
}
lie_status lie_cuda_gdn_cycle_enqueue(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t li,
                                     const lie_cuda_gdn_round_args *a,lie_cuda_span guard,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!loan(a,sizeof(*a),_Alignof(lie_cuda_gdn_round_args)) || internal(p,a,sizeof(*a)) ||
       storage_overlap(p,a,sizeof(*a)) ||
       !ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_ACTIVE || s.phase!=LIE_PENDING_ACTIVE ||
       li!=s.layers_attempted || li>=p->options.layers || !scalar(p,guard,1))
        return fail(e,LIE_INVALID,"Invalid GDN cycle numerical submission");
    if(p->factory.acquire)r=guard.data?lie_cuda_gdn_round_factory_guard_validate(a,guard,e):lie_cuda_gdn_round_factory_validate(a,e);
    else r=guard.data?lie_cuda_gdn_round_guard_validate(a,guard,e):lie_cuda_gdn_round_validate(a,e);
    if(r!=LIE_OK)return r;
    lie_cuda_gdn_cycle_weights w={a->front.buffers[LIE_GDN_IO_CONV_W],a->front.buffers[LIE_GDN_IO_A_LOG],
        a->front.buffers[LIE_GDN_IO_DT_BIAS],a->back.buffers[LIE_GDN_IO_NORM_W],a->back.epsilon,a->front.convention};
    lie_cuda_gdn_round_args canonical;r=layer(p,li,&w,&canonical,e);if(r!=LIE_OK)return r;
    if(a->front.rows!=canonical.front.rows || a->front.streams!=canonical.front.streams ||
       a->front.nk!=p->nk || a->front.nv!=p->nv || a->tree.nodes!=canonical.tree.nodes ||
       a->tree.streams!=canonical.tree.streams || a->tree.max_rows!=canonical.tree.max_rows || a->tree.slots ||
       a->tree.hk!=p->nk || a->tree.hv!=p->nv || a->tree.dv!=128u ||
       a->tree.key_type!=LIE_GDN_TREE_F32 || a->tree.table_mode!=1u || a->tree.save_final!=canonical.tree.save_final ||
       a->front.stream!=p->stream || a->tree.stream!=p->stream || a->back.stream!=p->stream ||
       a->front.launch.device!=p->device || a->tree.launch.device!=p->device || a->back.launch.device!=p->device ||
       a->tree.pending_nodes!=canonical.tree.pending_nodes || a->tree.pending_width!=canonical.tree.pending_width ||
       a->tree.pending_row_stride!=canonical.tree.pending_row_stride || a->tree.pending_count_stride!=canonical.tree.pending_count_stride ||
       !exact(a->front.conv_loans,canonical.front.conv_loans) || !exact(a->tree.state_loans,canonical.tree.state_loans) ||
       !exact(a->tree.final_loans,canonical.tree.final_loans))
        return fail(e,LIE_INVALID,"GDN cycle descriptor differs from retained cohort");
    for(unsigned i=0;i<LIE_GDN_IO_BUFFER_COUNT;++i)
        if(!exact(a->front.buffers[i],canonical.front.buffers[i]) || !exact(a->back.buffers[i],canonical.back.buffers[i]))
            return fail(e,LIE_INVALID,"GDN cycle IO descriptor differs from retained arena");
    for(unsigned i=0;i<LIE_GDN_TREE_BUFFER_COUNT;++i)if(!exact(a->tree.buffers[i],canonical.tree.buffers[i]))
        return fail(e,LIE_INVALID,"GDN cycle tree descriptor differs from retained scratch banks");
    r=lie_pending_rows_attempt(p->core,t,li,e);if(r!=LIE_OK)return r;
    if(!s.layers_attempted)p->round.common_guard=guard;
    p->round.same_guard&=guard.data && exact(guard,p->round.common_guard);
    if(p->factory.acquire)r=factory_run(p,a,guard,e);
    else r=guard.data?lie_cuda_gdn_round_guard_enqueue(a,guard,e):lie_cuda_gdn_round_enqueue(a,e);
    return r==LIE_OK?r:poison(p,r==LIE_INVALID?LIE_BACKEND_FAILED:r,e,"GDN cycle numerical submission failed; retain loans for drain");
}
static lie_status record(lie_cuda_gdn_cycle *p,lie_cuda_span status,lie_error *e) {
    *status_word(p)=UINT32_MAX;
    lie_status r=LIE_OK;
    if(status.data)r=cuda_result(p,cudaMemcpyAsync(status_word(p),status.data,4,cudaMemcpyDeviceToHost,p->stream),e);
    if(r!=LIE_OK)return r;
    return cuda_result(p,cudaEventRecord(p->round.event,p->stream),e);
}
lie_status lie_cuda_gdn_cycle_seal(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_cuda_span status,
                                  uint32_t outcome,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_ACTIVE || s.phase!=LIE_PENDING_ACTIVE || outcome>LIE_PENDING_UNCERTAIN ||
       !scalar(p,status,outcome!=LIE_PENDING_EXECUTED) ||
       (outcome==LIE_PENDING_EXECUTED && s.layers_attempted!=p->options.layers) ||
       (outcome==LIE_PENDING_SUPPRESSED && s.layers_attempted && (!p->round.same_guard || !exact(status,p->round.common_guard))))
        return fail(e,LIE_INVALID,"Invalid GDN cycle completion frontier");
    r=record(p,status,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_seal(p->core,t,e);if(r!=LIE_OK)return poison(p,r,e,"Core refused recorded GDN cycle frontier");
    p->round.outcome=outcome;p->round.phase=LIE_GDN_CYCLE_SEALED;return LIE_OK;
}
static lie_status query(lie_cuda_gdn_cycle *p,uint32_t *done,lie_error *e) {
    cudaError_t ce=cudaEventQuery(p->round.event);
    if(ce==cudaErrorNotReady){*done=0;return LIE_OK;}
    lie_status r=cuda_result(p,ce,e);if(r==LIE_OK)*done=1;return r;
}
lie_status lie_cuda_gdn_cycle_poll(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t *done,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || !loan(done,sizeof(*done),_Alignof(uint32_t)) || internal(p,done,sizeof(*done)) ||
       storage_overlap(p,done,sizeof(*done)) || state_overlap(p,done,sizeof(*done)) ||
       !(p->round.phase==LIE_GDN_CYCLE_SEALED || p->round.phase==LIE_GDN_CYCLE_READY))
        return fail(e,LIE_INVALID,"GDN cycle has no sealed numerical completion");
    if(p->round.phase==LIE_GDN_CYCLE_READY){*done=1;return LIE_OK;}
    uint32_t observed=0;r=query(p,&observed,e);if(r!=LIE_OK)return r;
    if(!observed){*done=0;return LIE_OK;}
    uint32_t outcome=p->round.outcome;
    if((outcome==LIE_PENDING_EXECUTED && *status_word(p)) ||
       (outcome==LIE_PENDING_SUPPRESSED && s.layers_attempted && !*status_word(p)))outcome=LIE_PENDING_UNCERTAIN;
    r=retire_table_hosts(p,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_complete(p->core,t,outcome,e);
    p->round.phase=r==LIE_OK?LIE_GDN_CYCLE_READY:LIE_GDN_CYCLE_FAILED;*done=1;return r;
}
lie_status lie_cuda_gdn_cycle_accept_begin(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,const int32_t *kept,
                                          uint32_t n,lie_cuda_gdn_cycle_commit *out,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_READY || n!=p->round.tables.info.streams ||
       !loan(kept,(uint64_t)n*4u,_Alignof(int32_t)) || internal(p,kept,(uint64_t)n*4u) ||
       !loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle_commit)) || internal(p,out,sizeof(*out)) ||
       storage_overlap(p,kept,(uint64_t)n*4u) ||
       storage_overlap(p,out,sizeof(*out)) ||
       overlap(kept,(uint64_t)n*4u,out,sizeof(*out)) || state_overlap(p,kept,(uint64_t)n*4u) ||
       state_overlap(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid GDN cycle acceptance counts or frontier");
    if(p->round.paired) {
        /* There are no retained operands once the alternate banks are
         * complete. The convolution shift still consumes each accepted row. */
        for(uint32_t i=0;i<n;++i)
            if(kept[i]!=1)return fail(e,LIE_INVALID,"Paired GDN acceptance requires every submitted token");
        memset(counts(p),0,(size_t)n*4u);
        r=lie_pending_rows_prepare_accept(p->core,t,counts(p),n,e);
    } else r=lie_pending_rows_prepare_accept(p->core,t,kept,n,e);
    if(r!=LIE_OK)return r;
    memcpy(counts(p),kept,(size_t)n*4u);p->round.phase=LIE_GDN_CYCLE_ACCEPTING;p->round.convolution_attempted=0;
    *out=(lie_cuda_gdn_cycle_commit){{counts(p),(uint64_t)n*4u},
        span(p,LIE_GDN_CYCLE_PROJECTION,0,(uint64_t)p->options.layers*p->layout.projection_bytes),
        span(p,LIE_GDN_CYCLE_POINTERS,p->round.tables.info.conv*8u,(uint64_t)p->options.layers*n*8u),
        span(p,LIE_GDN_CYCLE_INTEGERS,p->round.tables.info.starts*4u,((uint64_t)n+1u)*4u),
        n,p->options.layers,p->round.tables.info.rows,p->options.max_rows,p->nk,p->nv};
    return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_accept_convolution(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_ACCEPTING || s.phase!=LIE_PENDING_COMMITTING || p->round.convolution_attempted)
        return fail(e,LIE_INVALID,"GDN cycle has no unsubmitted admitted convolution commit");
    const lie_cuda_gdn_tables_info *info=&p->round.tables.info;
    uint32_t n=info->streams,c=(2u*p->nk+p->nv)*128u,pw=c+p->nv*128u+2u*p->nv;
    lie_cuda_window_shift_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=p->options.layers,.streams=n,
        .rows=info->rows,.max_rows=p->options.max_rows,.channels=c,.taps=3,.row_stride=pw,
        .layer_stride=p->layout.projection_bytes/2u,.launch=p->window_launch,.stream=p->stream,
        .window_loans=p->round.tables.convolution,.kept={counts(p),(uint64_t)n*4u},
        .starts={(int32_t *)p->round.tables.integers.data+info->starts,((uint64_t)n+1u)*4u}};
    a.buffers[LIE_WINDOW_SHIFT_NEW]=span(p,LIE_GDN_CYCLE_PROJECTION,0,(uint64_t)p->options.layers*p->layout.projection_bytes);
    a.buffers[LIE_WINDOW_SHIFT_TABLE]=span(p,LIE_GDN_CYCLE_POINTERS,info->conv*8u,(uint64_t)p->options.layers*n*8u);
    /* Factory counts stay genuinely absent until after complete preflight. */
    a.buffers[LIE_WINDOW_SHIFT_COUNTS]=p->table_factory.acquire?
        (lie_cuda_span){0}:span(p,LIE_GDN_CYCLE_COMMIT_COUNTS,0,(uint64_t)n*4u);
    a.buffers[LIE_WINDOW_SHIFT_STARTS]=span(p,LIE_GDN_CYCLE_INTEGERS,info->starts*4u,((uint64_t)n+1u)*4u);
    const unsigned paired=p->round.paired;
    const lie_cuda_span final=paired?span(p,LIE_GDN_CYCLE_POINTERS,p->round.tables.pointers.bytes,
                                        (uint64_t)p->options.layers*n*8u):(lie_cuda_span){0};
    lie_cuda_window_shift_sizes sizes;
    if(paired)r=lie_cuda_window_shift_paired_validate(&a,final,p->round.destination_convolution,&sizes,e);
    else r=p->table_factory.acquire?lie_cuda_window_shift_factory_validate(&a,&sizes,e):
        lie_cuda_window_shift_validate(&a,&sizes,e);
    if(r!=LIE_OK)return r;
    /* Original Tables remain sealed through retirement. Acceptance counts
     * have their own bounded slice, reused only after the second event retires. */
    p->round.convolution_attempted=1;
    if(p->table_factory.acquire) {
        r=upload_table(p,LIE_GDN_CYCLE_COMMIT_COUNTS,(lie_cuda_span){counts(p),(uint64_t)n*4u},e);
        a.buffers[LIE_WINDOW_SHIFT_COUNTS]=span(p,LIE_GDN_CYCLE_COMMIT_COUNTS,0,(uint64_t)n*4u);
    } else r=cuda_result(p,cudaMemcpyAsync(a.buffers[LIE_WINDOW_SHIFT_COUNTS].data,counts(p),(size_t)n*4u,
                                         cudaMemcpyHostToDevice,p->stream),e);
    if(r!=LIE_OK)return r;
    if(paired)r=lie_cuda_window_shift_paired_enqueue(&a,final,p->round.destination_convolution,e);
    else r=lie_cuda_window_shift_enqueue(&a,e);
    return r==LIE_OK?r:poison(p,r,e,"GDN convolution commit submission failed; retain loans for drain");
}
lie_status lie_cuda_gdn_cycle_accept_seal(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_cuda_span status,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_ACCEPTING || s.phase!=LIE_PENDING_COMMITTING ||
       (p->round.paired && !p->round.convolution_attempted) || !scalar(p,status,0))
        return fail(e,LIE_INVALID,"Invalid GDN cycle acceptance completion");
    r=record(p,status,e);if(r!=LIE_OK)return r;
    /* The ordered queue now owns the commit. Publish the frozen next-round
     * replay indices as gdn_multi.keep does, retaining this round's GPU fault
     * and table loans until accept_poll settles the queued result. */
    if(!p->round.paired) {
        r=lie_pending_rows_publish_queued_accept(p->core,t,e);
        if(r!=LIE_OK)return poison(p,r,e,"Cannot publish queued GDN acceptance");
    }
    p->round.phase=LIE_GDN_CYCLE_ACCEPT_SEALED;return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_accept_poll(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,uint32_t *done,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,1,&s,e);if(r!=LIE_OK)return r;
    const unsigned paired=p->round.paired;
    const unsigned accepted=paired&&p->round.phase==LIE_GDN_CYCLE_IDLE&&p->round.convolution_attempted;
    if(!ticket(p,t) || (!accepted && p->round.phase!=LIE_GDN_CYCLE_ACCEPT_SEALED) || !loan(done,sizeof(*done),_Alignof(uint32_t)) || internal(p,done,sizeof(*done)) ||
       storage_overlap(p,done,sizeof(*done)) || state_overlap(p,done,sizeof(*done)))
        return fail(e,LIE_INVALID,"GDN cycle has no sealed acceptance completion");
    if(accepted){*done=1;return LIE_OK;}
    uint32_t observed=0;r=query(p,&observed,e);if(r!=LIE_OK)return r;
    if(!observed){*done=0;return LIE_OK;}
    r=retire_tables(p,e);if(r!=LIE_OK)return r;
    r=paired?lie_pending_rows_finish_accept(p->core,t,*status_word(p)==0,e):
        lie_pending_rows_settle_queued_accept(p->core,t,*status_word(p)==0,e);
    p->round.destination_convolution=(lie_cuda_span){0};
    p->round.destination_recurrent=(lie_cuda_span){0};
    p->round.phase=r==LIE_OK?LIE_GDN_CYCLE_IDLE:LIE_GDN_CYCLE_FAILED;*done=1;return r;
}
int lie_cuda_gdn_cycle_paired(const lie_cuda_gdn_cycle *p) {
    return p&&p->round.paired;
}
lie_status lie_cuda_gdn_cycle_discard(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,0,&s,e);if(r!=LIE_OK)return r;
    if(!ticket(p,t) || p->round.phase!=LIE_GDN_CYCLE_READY)return fail(e,LIE_INVALID,"GDN cycle is not ready for discard");
    r=retire_tables(p,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_discard(p->core,t,e);
    if(r==LIE_OK) {
        p->round.destination_convolution=(lie_cuda_span){0};
        p->round.destination_recurrent=(lie_cuda_span){0};
        p->round.phase=LIE_GDN_CYCLE_IDLE;
    }
    return r;
}
lie_status lie_cuda_gdn_cycle_abort(lie_cuda_gdn_cycle *p,lie_pending_rows_ticket t,lie_error *e) {
    lie_pending_rows_status s;lie_status r=check(p,1,&s,e);if(r!=LIE_OK)return r;
    uint64_t queued=0;r=lie_pending_rows_queued_generation(p->core,&queued,e);if(r!=LIE_OK)return r;
    if(t.owner!=p->core || !t.generation ||
       !(queued==t.generation || (s.generation==t.generation && s.phase!=LIE_PENDING_IDLE)))
        return fail(e,LIE_INVALID,"Invalid enclosing-model GDN abort");
    p->round.ticket=t;p->round.phase=LIE_GDN_CYCLE_FAILED;return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_close(lie_cuda_gdn_cycle **out,lie_error *e) {
    if(!loan(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle *)))return fail(e,LIE_INVALID,"Missing GDN cycle handle");
    lie_cuda_gdn_cycle *p=*out;if(!p)return LIE_OK;
    lie_pending_rows_status s;lie_status r=check(p,1,&s,e);if(r!=LIE_OK)return r;
    if(internal(p,out,sizeof(*out)) || storage_overlap(p,out,sizeof(*out)) ||
       (p->round.phase!=LIE_GDN_CYCLE_IDLE && p->round.phase!=LIE_GDN_CYCLE_FAILED) ||
       (p->round.phase==LIE_GDN_CYCLE_IDLE && p->round.ticket.generation && s.phase!=LIE_PENDING_IDLE && s.phase!=LIE_PENDING_FAILED))
        return fail(e,LIE_INVALID,"GDN cycle still retains active borrowers");
    if(p->round.phase==LIE_GDN_CYCLE_FAILED) {
        r=cuda_result(p,cudaStreamSynchronize(p->stream),e);if(r!=LIE_OK)return r;
        uint64_t queued=0;r=lie_pending_rows_queued_generation(p->core,&queued,e);if(r!=LIE_OK)return r;
        if(p->round.ticket.generation && queued==p->round.ticket.generation) {
            r=lie_pending_rows_settle_queued_accept(p->core,p->round.ticket,0,e);
            if(r!=LIE_BACKEND_FAILED)return r==LIE_OK?
                fail(e,LIE_BACKEND_FAILED,"Failed GDN close did not poison queued acceptance"):r;
        }
        if(p->round.ticket.generation && s.generation==p->round.ticket.generation) {
            if(s.phase==LIE_PENDING_ACTIVE){r=lie_pending_rows_seal(p->core,p->round.ticket,e);if(r!=LIE_OK)return r;s.phase=LIE_PENDING_SEALED;}
            if(s.phase==LIE_PENDING_SEALED)r=lie_pending_rows_complete(p->core,p->round.ticket,LIE_PENDING_UNCERTAIN,e);
            else if(s.phase==LIE_PENDING_COMMITTING)r=lie_pending_rows_finish_accept(p->core,p->round.ticket,0,e);
            if(r!=LIE_OK && r!=LIE_BACKEND_FAILED)return r;
        }
    }
    if(p->round.temporary_y.data) {r=retire_y(p,e);if(r!=LIE_OK)return poison(p,r,e,"Cannot retire failed original GDN Y loan");}
    r=retire_tables(p,e);if(r!=LIE_OK)return r;
    if(p->round.host){r=cuda_result(p,cudaFreeHost(p->round.host),e);if(r!=LIE_OK)return r;p->round.host=NULL;}
    if(p->round.event){r=cuda_result(p,cudaEventDestroy(p->round.event),e);if(r!=LIE_OK)return r;p->round.event=NULL;}
    r=lie_cuda_gdn_pending_close(&p->round.binding,e);if(r!=LIE_OK)return r;
    free(p);*out=NULL;return LIE_OK;
}
