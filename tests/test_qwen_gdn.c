/* SPDX-License-Identifier: MIT */
/* Reuse the metadata-only CUDA endpoint and actual shared buffer/pool owners.
 * No DEVICE payload is allocated/dereferenced or numerically emulated. */
#define main prior_buffers_fixture_main
#define cudaStreamSynchronize original_buffers_sync
#include "test_qwen_buffers.c"
#undef main
#undef cudaStreamSynchronize
#include "cuda_qwen_gdn_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include "lie/cuda_window_shift.h"
static unsigned numeric,not_ready,factory_requests;
static uint64_t requested_y;
static uint32_t *status_destination;
static lie_cuda_qwen_gdn *observed;
static lie_cuda_gdn_cycle *query_cycle;
static unsigned emit_tables,table_uploads,fail_upload_field,fail_query_frontier;
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    cudaError_t r=original_buffers_sync(stream);
    if(r==cudaSuccess && status_destination) {*status_destination=0;status_destination=NULL;}
    return r;
}
static int inside(const void *data,uint64_t bytes) {
    uintptr_t at=(uintptr_t)data;
    for(unsigned i=0;i<512;++i) {
        uintptr_t base=(uintptr_t)segments_live[i].p;
        if(base && at>=base && at-base<=segments_live[i].bytes && bytes<=segments_live[i].bytes-(at-base))return 1;
    }
    return 0;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t stream) {
    assert(stream==compute_stream && bytes && src && dst);
    if(fault())return cudaErrorUnknown;
    if(kind==cudaMemcpyHostToDevice) {
        assert(inside(dst,bytes));
        if(observed && observed->cycle)for(unsigned i=0;i<3;++i)if(src==observed->cycle->round.table_host[i].data) {
            assert(observed->cycle->round.table_host[i].bytes==bytes && observed->cycle->round.fields.buffers[LIE_GDN_CYCLE_INTEGERS+i].data==dst);
            if(fail_upload_field==LIE_GDN_CYCLE_INTEGERS+i)return cudaErrorUnknown;
            ++table_uploads;
        }
    }
    else {assert(kind==cudaMemcpyDeviceToHost && bytes==4 && inside(src,bytes));status_destination=dst;}
    ++queued;return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {assert(event && stream==compute_stream);return fault()?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t event) {
    assert(event);if(fault())return cudaErrorUnknown;
    lie_cuda_gdn_cycle *cycle=query_cycle?query_cycle:observed?observed->cycle:NULL;
    if(cycle && fail_query_frontier==
       (cycle->round.fields.buffers[LIE_GDN_CYCLE_COMMIT_COUNTS].data?2u:1u))return cudaErrorUnknown;
    if(not_ready) {--not_ready;return cudaErrorNotReady;}
    if(status_destination) {*status_destination=0;status_destination=NULL;}
    queued=0;return cudaSuccess;
}
static lie_status prepared(lie_cuda_gdn_tree_launch *out) {*out=(lie_cuda_gdn_tree_launch){1,sizeof(*out),0,INT32_MAX,65535,65535,65536};return LIE_OK;}
lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *out,lie_error *e) {(void)e;return prepared(out);}
lie_status lie_cuda_gdn_tree_prepare(lie_cuda_gdn_tree_launch *out,lie_error *e) {(void)e;return prepared(out);}
lie_status lie_cuda_window_shift_prepare(lie_cuda_window_shift_launch *out,lie_error *e) {(void)e;*out=(lie_cuda_window_shift_launch){1,sizeof(*out),0,INT32_MAX,65535,65535,128};return LIE_OK;}
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a,lie_error *e) {
    lie_cuda_gdn_io_sizes z;assert(lie_cuda_gdn_io_validate(a,&z,e)==LIE_OK);
    assert(a->stream==compute_stream && observed && numeric%3u==(a->kind==LIE_GDN_IO_FRONT?0u:2u));
    if(a->kind==LIE_GDN_IO_BACK)assert(a->buffers[LIE_GDN_IO_Y].data==observed->cycle->round.temporary_y.data &&
        a->buffers[LIE_GDN_IO_Y].bytes==requested_y);
    ++numeric;++queued;return LIE_OK;
}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a,lie_error *e) {
    lie_cuda_gdn_tree_sizes z;assert(lie_cuda_gdn_tree_validate(a,&z,e)==LIE_OK && numeric%3u==1u);
    assert(a->buffers[LIE_GDN_TREE_Y].data==observed->cycle->round.temporary_y.data && inside(a->buffers[LIE_GDN_TREE_Y].data,z.bytes[LIE_GDN_TREE_Y]));
    requested_y=(uint64_t)a->nodes*a->hv*128u*2u;assert(a->buffers[LIE_GDN_TREE_Y].bytes==requested_y);
    ++factory_requests;++numeric;++queued;return LIE_OK;
}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span g,lie_error *e) {assert(lie_cuda_gdn_io_guard_validate(a,g,e)==LIE_OK);return lie_cuda_gdn_io_enqueue(a,e);}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a,lie_cuda_span g,lie_error *e) {assert(lie_cuda_gdn_tree_guard_validate(a,g,e)==LIE_OK);return lie_cuda_gdn_tree_enqueue(a,e);}
lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *a,lie_error *e) {lie_cuda_window_shift_sizes z;assert(lie_cuda_window_shift_validate(a,&z,e)==LIE_OK);++queued;return LIE_OK;}
static lie_cuda_qwen_buffers_group *group(lie_cuda_memory *m,const lie_qwen_mlx_config *c) {
    lie_cuda_qwen_buffers_group_options o={1,sizeof(o),5,6,2048,262144,1,1,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_qwen_buffers_group *g=NULL;assert(lie_cuda_qwen_buffers_group_create(c,&o,m,&g,NULL)==LIE_OK);return g;
}
static lie_cuda_qwen_gdn_options gdn_options(void) {return (lie_cuda_qwen_gdn_options){1,sizeof(lie_cuda_qwen_gdn_options),5,35,UINT64_MAX,UINT64_MAX,UINT64_MAX};}
static void cleanup(lie_cuda_qwen_gdn **p,lie_cuda_qwen_buffers_group **g,lie_cuda_memory **m) {
    fail_at=0;assert(lie_cuda_qwen_gdn_close(p,NULL)==LIE_OK && !*p);
    assert(lie_cuda_qwen_buffers_group_close(g,NULL)==LIE_OK && !*g);clean(m);observed=NULL;
}
static void emit_round(lie_cuda_gdn_cycle *p) {
    const lie_cuda_gdn_tables_args *a=p->round.tables.args;const lie_cuda_gdn_segment *segs=a->segments.data;
    printf("{\"rows\":%u,\"layers\":%u,\"nk\":%u,\"nv\":%u,\"parity\":%u,\"segments\":[",p->round.tables.info.rows,a->layers,a->nk,a->nv,a->current_parity);
    for(unsigned s=0;s<a->streams;++s) {
        printf("%s{\"rows\":%u,\"held\":[",s?",":"",segs[s].rows);
        const int32_t *held=segs[s].pending_rows.data;
        for(unsigned j=0;j<segs[s].pending_count;++j)printf("%s%d",j?",":"",held[j]);
        printf("],\"conv\":[");const lie_cuda_span *conv=segs[s].conv_loans.data,*rec=segs[s].state_loans.data;
        for(unsigned li=0;li<a->layers;++li)printf("%s%llu",li?",":"",(unsigned long long)(uintptr_t)conv[li].data);
        printf("],\"rec\":[");for(unsigned li=0;li<a->layers;++li)printf("%s%llu",li?",":"",(unsigned long long)(uintptr_t)rec[li].data);
        printf("]}");
    }
    printf("],\"integers\":[");const int32_t *ints=p->round.table_host[0].data;const int64_t *ptrs=p->round.table_host[1].data;
    for(uint64_t i=0;i<p->round.table_host[0].bytes/4u;++i)printf("%s%d",i?",":"",ints[i]);
    printf("],\"pointers\":[");for(uint64_t i=0;i<p->round.table_host[1].bytes/8u;++i)printf("%s%lld",i?",":"",(long long)ptrs[i]);
    printf("],\"i32_bytes\":%llu,\"i64_bytes\":%llu}\n",(unsigned long long)p->round.table_host[0].bytes,(unsigned long long)p->round.table_host[1].bytes);
}
static void replay(lie_cuda_qwen_gdn *p) {
    observed=p;lie_cuda_qwen_gdn_view v;assert(lie_cuda_qwen_gdn_hold(p,&v,NULL)==LIE_OK);
    lie_cuda_span conv[3][LIE_QWEN_MLX_LAYERS],rec[3][LIE_QWEN_MLX_LAYERS];lie_cuda_gdn_pending_state states[3];
    for(unsigned s=0;s<3;++s) {
        assert(lie_pending_rows_add(v.core,s+1,NULL)==LIE_OK);
        for(unsigned li=0;li<p->sizes.core.layers;++li) {
            conv[s][li]=(lie_cuda_span){fake(3u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u),3u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u};
            rec[s][li]=(lie_cuda_span){fake((uint64_t)p->sizes.nv*128u*128u*4u),(uint64_t)p->sizes.nv*128u*128u*4u};
        }
        states[s]=(lie_cuda_gdn_pending_state){s+1,{conv[s],p->sizes.core.layers*sizeof(lie_cuda_span)},{rec[s],p->sizes.core.layers*sizeof(lie_cuda_span)}};
    }
    void *status=NULL;assert(lie_cuda_memory_allocate(p->memory,4,&status,NULL)==LIE_OK);
    void *first_i32=NULL,*first_i64=NULL;uint64_t cached_after_first=0;
    for(unsigned round=0;round<2;++round) {
        lie_pending_rows_input first[]={{1,2},{2,3},{3,1}},second[]={{3,1},{1,1},{2,2}};lie_pending_rows_ticket ticket;
        assert(lie_pending_rows_begin(v.core,round?second:first,3,&ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_begin(v.cycle,ticket,(lie_cuda_span){states,sizeof(states)},NULL)==LIE_OK);
        assert(v.cycle->round.table_host[0].bytes==v.cycle->round.tables.info.i32_bytes && v.cycle->round.table_host[1].bytes==v.cycle->round.tables.info.i64_bytes);
        assert(!memcmp(v.cycle->round.table_host[0].data,v.cycle->round.tables.integers.data,(size_t)v.cycle->round.tables.integers.bytes));
        assert(!memcmp(v.cycle->round.table_host[1].data,v.cycle->round.tables.pointers.data,(size_t)v.cycle->round.tables.pointers.bytes));
        if(!round) {first_i32=v.cycle->round.table_host[0].data;first_i64=v.cycle->round.table_host[1].data;}
        else assert(v.cycle->round.table_host[0].data==first_i32 && v.cycle->round.table_host[1].data==first_i64);
        if(emit_tables)emit_round(v.cycle);
        uint32_t before_sync=syncs;numeric=0;
        for(unsigned li=0;li<p->sizes.core.layers;++li) {
            lie_cuda_gdn_cycle_weights w={{fake(4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u),4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u},
                {fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(256),256},1e-6f,LIE_GDN_TENSORFOLD};
            lie_cuda_gdn_round_args a;assert(lie_cuda_gdn_cycle_layer(v.cycle,ticket,li,&w,&a,NULL)==LIE_OK);
            assert(!a.tree.buffers[LIE_GDN_TREE_Y].data && a.front.rows==(round?4u:6u));
            if(round)assert(a.tree.pending_nodes==6 && a.tree.pending_width==2);
            assert(lie_cuda_gdn_cycle_enqueue(v.cycle,ticket,li,&a,(lie_cuda_span){0},NULL)==LIE_OK);
            assert(!v.cycle->round.temporary_y.data && !v.fields.buffers[LIE_GDN_CYCLE_Y].data);
        }
        assert(syncs==before_sync && numeric==p->sizes.core.layers*3u);
        assert(lie_cuda_gdn_cycle_seal(v.cycle,ticket,(lie_cuda_span){status,4},LIE_PENDING_EXECUTED,NULL)==LIE_OK);
        uint32_t done=9;not_ready=1;assert(lie_cuda_gdn_cycle_poll(v.cycle,ticket,&done,NULL)==LIE_OK && !done);
        assert(lie_cuda_gdn_cycle_poll(v.cycle,ticket,&done,NULL)==LIE_OK && done);
        assert(!v.cycle->round.table_host[0].data && !v.cycle->round.table_host[1].data);
        assert(v.cycle->round.fields.buffers[LIE_GDN_CYCLE_INTEGERS].data && v.cycle->round.fields.buffers[LIE_GDN_CYCLE_POINTERS].data);
        assert(lie_cuda_qwen_gdn_release(p,NULL)==LIE_OK);
        uint32_t no_wait=syncs;lie_cuda_qwen_gdn *still=p;
        assert(lie_cuda_qwen_gdn_close(&still,NULL)==LIE_INVALID && still==p && syncs==no_wait);
        assert(lie_cuda_qwen_gdn_hold(p,&v,NULL)==LIE_OK);
        int32_t kept[]={1,2,0};if(round)kept[0]=kept[1]=0;lie_cuda_gdn_cycle_commit commit;
        assert(lie_cuda_gdn_cycle_accept_begin(v.cycle,ticket,kept,3,&commit,NULL)==LIE_OK);
        assert(commit.projection.data==p->window.tensors[LIE_QWB_PROJ].data);
        assert(lie_cuda_gdn_cycle_accept_convolution(v.cycle,ticket,NULL)==LIE_OK);
        assert(v.cycle->round.table_host[2].bytes==12 && !memcmp(v.cycle->round.table_host[2].data,kept,sizeof(kept)));
        assert(lie_cuda_gdn_cycle_accept_seal(v.cycle,ticket,(lie_cuda_span){status,4},NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_poll(v.cycle,ticket,&done,NULL)==LIE_OK && done);
        for(unsigned i=0;i<3;++i)assert(!v.cycle->round.table_host[i].data && !v.cycle->round.fields.buffers[LIE_GDN_CYCLE_INTEGERS+i].data);
        if(!round)cached_after_first=p->pinned_cached_bytes;else assert(p->pinned_cached_bytes==cached_after_first);
    }
    assert(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){status,4},NULL)==LIE_OK);
    assert(lie_cuda_qwen_gdn_release(p,NULL)==LIE_OK);
}
static void *foreign_gdn(void *ctx) {
    lie_cuda_qwen_gdn *p=ctx;lie_cuda_qwen_gdn_view v;uint32_t before=calls;
    assert(lie_cuda_qwen_gdn_hold(p,&v,NULL)==LIE_WRONG_OWNER && calls==before);return NULL;
}
static void original_oracle(lie_qwen_mlx_config c) {
    const uint32_t rows[]={1,7,35,2048},layers[]={1,36},counts[]={1,5};
    for(unsigned h=0;h<2;++h)for(unsigned r=0;r<4;++r)for(unsigned l=0;l<2;++l)for(unsigned s=0;s<2;++s) {
        c.key_heads=h?16:8;c.value_heads=h?48:24;c.layers=layers[l];
        for(unsigned li=0;li<c.layers;++li)c.layer_types[li]=LIE_QWEN_LINEAR;
        lie_cuda_qwen_gdn_options o=gdn_options();o.max_rows=rows[r];o.max_streams=counts[s];lie_cuda_qwen_gdn_sizes z;
        assert(lie_cuda_qwen_gdn_plan(&c,&o,&z,NULL)==LIE_OK);
        printf("{\"rows\":%u,\"streams\":%u,\"layers\":%u,\"nk\":%u,\"nv\":%u,\"scratch_bytes\":[",o.max_rows,o.max_streams,c.layers,c.key_heads,c.value_heads);
        for(unsigned i=0;i<5;++i)printf("%s%llu",i?",":"",(unsigned long long)z.fields.bytes[i]);
        printf("],\"transient_y_max_bytes\":%llu,\"fixed_device_bytes\":%llu}\n",
            (unsigned long long)z.transient_y_max_bytes,(unsigned long long)z.fixed_device_bytes);
    }
    assert(!calls && !numeric && !streams && !factory_requests);
}
static lie_cuda_gdn_table_factory original_tables;
static lie_cuda_span actual_host[3],actual_device[3];
static unsigned bad_field,bad_loan,fail_acquisition,fail_host_retirement,fail_device_retirement;
static lie_status table_acquire(void *ctx,lie_cuda_gdn_cycle_field field,uint64_t bytes,lie_cuda_span *host,lie_cuda_span *device,lie_error *e) {
    lie_cuda_qwen_gdn *p=ctx;unsigned i=field-LIE_GDN_CYCLE_INTEGERS;
    uint32_t before=calls,done=7;
    assert(lie_cuda_gdn_cycle_poll(p->cycle,p->cycle->round.ticket,&done,NULL)==LIE_INVALID && done==7 && calls==before);
    if(field==bad_field && fail_acquisition==1)return LIE_RESOURCE_LIMIT;
    lie_status r=original_tables.acquire(ctx,field,bytes,host,device,e);if(r!=LIE_OK)return r;
    actual_host[i]=*host;actual_device[i]=*device;
    if(field!=bad_field)return LIE_OK;
    if(fail_acquisition==2)return LIE_RESOURCE_LIMIT;
    if(bad_loan==1)*host=(lie_cuda_span){0};
    if(bad_loan==2)--host->bytes;
    if(bad_loan==3)host->data=(char *)host->data+1;
    if(bad_loan==4)host->data=(void *)(uintptr_t)(UINTPTR_MAX-1u);
    if(bad_loan==5)*device=(lie_cuda_span){0};
    if(bad_loan==6)--device->bytes;
    if(bad_loan==7)device->data=(char *)device->data+1;
    if(bad_loan==8)device->data=(void *)(uintptr_t)(UINTPTR_MAX-1u);
    if(bad_loan==9)device->data=(char *)p->fields.buffers[LIE_GDN_CYCLE_K].data+p->sizes.fields.bytes[LIE_GDN_CYCLE_K]-256u;
    if(bad_loan==10)device->data=((lie_cuda_span *)p->cycle->round.tables.recurrent.data)[0].data;
    if(bad_loan==11)device->data=p->cycle->round.host;
    if(bad_loan==12)device->data=host->data;
    if(bad_loan==13)++device->bytes;
    if(bad_loan==20) {
        assert(original_tables.retire_host(ctx,field,*host,e)==LIE_OK);
        *host=actual_host[i]=(lie_cuda_span){0};
    }
    if(bad_loan==21) {
        assert(original_tables.retire_device(ctx,field,*device,e)==LIE_OK);
        *device=actual_device[i]=(lie_cuda_span){0};
    }
    /* Even an absent returned loan must remain retireable by the provider.
     * A nonnull zero-byte sentinel identifies its actual partial acquisition. */
    if(bad_loan==1)host->data=actual_host[i].data;
    if(bad_loan==5)device->data=actual_device[i].data;
    return LIE_OK;
}
static lie_status table_retire_host(void *ctx,lie_cuda_gdn_cycle_field field,lie_cuda_span span,lie_error *e) {
    (void)span;unsigned i=field-LIE_GDN_CYCLE_INTEGERS;
    if(field==fail_host_retirement)return LIE_BACKEND_FAILED;
    assert(actual_host[i].data);lie_status r=original_tables.retire_host(ctx,field,actual_host[i],e);
    if(r==LIE_OK)actual_host[i]=(lie_cuda_span){0};
    return r;
}
static lie_status table_retire_device(void *ctx,lie_cuda_gdn_cycle_field field,lie_cuda_span span,lie_error *e) {
    (void)span;unsigned i=field-LIE_GDN_CYCLE_INTEGERS;
    if(field==fail_device_retirement)return LIE_BACKEND_FAILED;
    assert(actual_device[i].data);lie_status r=original_tables.retire_device(ctx,field,actual_device[i],e);
    if(r==LIE_OK)actual_device[i]=(lie_cuda_span){0};
    return r;
}
static lie_status attempted_round(lie_cuda_qwen_gdn *p) {
    lie_cuda_qwen_gdn_view v;lie_status r=lie_cuda_qwen_gdn_hold(p,&v,NULL);assert(r==LIE_OK);observed=p;
    lie_cuda_span conv[LIE_QWEN_MLX_LAYERS],rec[LIE_QWEN_MLX_LAYERS];
    for(unsigned li=0;li<p->sizes.core.layers;++li) {
        conv[li]=(lie_cuda_span){fake(3u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u),3u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u};
        rec[li]=(lie_cuda_span){fake((uint64_t)p->sizes.nv*128u*128u*4u),(uint64_t)p->sizes.nv*128u*128u*4u};
    }
    lie_cuda_gdn_pending_state state={1,{conv,p->sizes.core.layers*sizeof(lie_cuda_span)},{rec,p->sizes.core.layers*sizeof(lie_cuda_span)}};
    assert(lie_pending_rows_add(v.core,1,NULL)==LIE_OK);lie_pending_rows_input in={1,2};lie_pending_rows_ticket ticket;
    assert(lie_pending_rows_begin(v.core,&in,1,&ticket,NULL)==LIE_OK);
    void *status=NULL;assert(lie_cuda_memory_allocate(p->memory,4,&status,NULL)==LIE_OK);numeric=0;
#define STEP(call) do { r=(call);if(r!=LIE_OK)goto finished; } while(0)
    STEP(lie_cuda_gdn_cycle_begin(v.cycle,ticket,(lie_cuda_span){&state,sizeof(state)},NULL));
    for(unsigned li=0;li<p->sizes.core.layers;++li) {
        lie_cuda_gdn_cycle_weights w={{fake(4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u),4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u},
            {fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(256),256},1e-6f,LIE_GDN_TENSORFOLD};
        lie_cuda_gdn_round_args a;STEP(lie_cuda_gdn_cycle_layer(v.cycle,ticket,li,&w,&a,NULL));
        STEP(lie_cuda_gdn_cycle_enqueue(v.cycle,ticket,li,&a,(lie_cuda_span){0},NULL));
    }
    uint32_t done=0;STEP(lie_cuda_gdn_cycle_seal(v.cycle,ticket,(lie_cuda_span){status,4},LIE_PENDING_EXECUTED,NULL));
    STEP(lie_cuda_gdn_cycle_poll(v.cycle,ticket,&done,NULL));assert(done);
    int32_t kept=1;lie_cuda_gdn_cycle_commit commit;STEP(lie_cuda_gdn_cycle_accept_begin(v.cycle,ticket,&kept,1,&commit,NULL));
    STEP(lie_cuda_gdn_cycle_accept_convolution(v.cycle,ticket,NULL));
    STEP(lie_cuda_gdn_cycle_accept_seal(v.cycle,ticket,(lie_cuda_span){status,4},NULL));
    STEP(lie_cuda_gdn_cycle_accept_poll(v.cycle,ticket,&done,NULL));assert(done);
finished:
    assert(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){status,4},NULL)==LIE_OK);
    assert(lie_cuda_qwen_gdn_release(p,NULL)==LIE_OK);return r;
#undef STEP
}
static void table_faults(const lie_qwen_mlx_config *c,const lie_cuda_qwen_gdn_options *o) {
    unsigned cases=0;
    for(unsigned field=LIE_GDN_CYCLE_INTEGERS;field<LIE_GDN_CYCLE_FIELD_COUNT;++field)for(unsigned mode=1;mode<=23;++mode) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,c);lie_cuda_qwen_gdn *p=NULL;
        assert(lie_cuda_qwen_gdn_create(c,o,m,g,&p,NULL)==LIE_OK);
        assert(p->secondary_cycle && p->secondary_cycle!=p->cycle &&
               p->secondary_cycle->round.host!=p->cycle->round.host &&
               p->secondary_cycle->round.event!=p->cycle->round.event &&
               p->secondary_cycle->round.binding!=p->cycle->round.binding);
        original_tables=p->cycle->table_factory;
        p->cycle->table_factory.acquire=table_acquire;p->cycle->table_factory.retire_host=table_retire_host;p->cycle->table_factory.retire_device=table_retire_device;
        bad_field=field;bad_loan=(mode<=13 || mode==20 || mode==21)?mode:0;fail_acquisition=mode==14?1:mode==15?2:0;
        fail_host_retirement=mode==16?field:0;fail_device_retirement=mode==17?field:0;fail_upload_field=mode==18?field:0;
        fail_query_frontier=mode==22?1:mode==23?2:0;
        if(mode==19) { /* Correct loans, then failed retirement and actual drain. */
            fail_host_retirement=field;
        }
        lie_status r=attempted_round(p);assert(r==(fail_acquisition?LIE_RESOURCE_LIMIT:LIE_BACKEND_FAILED));
        assert(p->cycle->round.phase==LIE_GDN_CYCLE_FAILED);
        lie_pending_rows_status state;assert(lie_pending_rows_snapshot(p->core,&state,NULL)==LIE_OK &&
                                             state.current_parity==(state.accepted_rounds&1u));
        if(mode==19 || mode>=22) {
            calls=0;fail_at=2;assert(lie_cuda_qwen_gdn_close(&p,NULL)==LIE_BACKEND_FAILED && p && p->cycle);
            for(unsigned i=0;i<3;++i)assert((actual_host[i].data!=NULL)==(p->cycle->round.table_host[i].data!=NULL));
            fail_at=0;
        }
        bad_field=bad_loan=fail_acquisition=fail_host_retirement=fail_device_retirement=fail_upload_field=fail_query_frontier=0;query_cycle=NULL;
        cleanup(&p,&g,&m);
        for(unsigned i=0;i<3;++i)assert(!actual_host[i].data && !actual_device[i].data);
        ++cases;
    }
    printf("HOST original round tables: %u acquisition/alias/upload/retirement/drain failures, queued bank publication and poison; no numerical CPU forward\n",cases);
}
static void factories_refusals(lie_cuda_qwen_gdn *p) {
    lie_cuda_gdn_cycle *other=NULL;unsigned before=calls;
    lie_cuda_gdn_table_factory tables=p->cycle->table_factory;
    lie_cuda_gdn_y_factory y=p->cycle->factory;
    for(unsigned mode=0;mode<7;++mode) {
        lie_cuda_gdn_table_factory bad=tables;
        if(mode==0)bad.abi_version++;
        if(mode==1)bad.struct_bytes--;
        if(mode==2)bad.acquire=NULL;
        if(mode==3)bad.retire_host=NULL;
        if(mode==4)bad.retire_device=NULL;
        assert(lie_cuda_gdn_cycle_create_factories(p->core,p->sizes.nk,p->sizes.nv,&p->fields,
            mode==5?NULL:&y,mode==6?NULL:&bad,p->stream,UINT64_MAX,UINT64_MAX,&other,NULL)==LIE_INVALID && !other && calls==before);
    }
    for(unsigned i=LIE_GDN_CYCLE_INTEGERS;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        lie_cuda_gdn_cycle_fields bad=p->fields;bad.buffers[i]=(lie_cuda_span){(void *)(uintptr_t)0x8000,p->sizes.fields.bytes[i]};
        assert(lie_cuda_gdn_cycle_create_factories(p->core,p->sizes.nk,p->sizes.nv,&bad,&y,&tables,
            p->stream,UINT64_MAX,UINT64_MAX,&other,NULL)==LIE_INVALID && !other && calls==before);
    }
    assert(lie_cuda_gdn_cycle_create_factories(p->core,p->sizes.nk,p->sizes.nv,&p->fields,&y,&tables,
        p->stream,p->sizes.fields.metadata_bytes,p->sizes.fields.pinned_bytes-1,&other,NULL)==LIE_RESOURCE_LIMIT && !other && calls==before);
}
static void pinned_bins(lie_cuda_qwen_gdn *p) {
    lie_cuda_gdn_table_factory f=p->cycle->table_factory;
    lie_cuda_span host[2]={{0},{0}},dev[2]={{0},{0}};
    assert(f.acquire(p,LIE_GDN_CYCLE_INTEGERS,12,&host[0],&dev[0],NULL)==LIE_OK);
    assert(f.acquire(p,LIE_GDN_CYCLE_INTEGERS,16,&host[1],&dev[1],NULL)==LIE_OK);
    assert(host[0].data!=host[1].data && host[0].bytes==12 && host[1].bytes==16);
    assert(p->pinned_cached_bytes==32);
    for(unsigned i=0;i<2;++i) {
        assert(f.retire_host(p,LIE_GDN_CYCLE_INTEGERS,host[i],NULL)==LIE_OK);
        assert(f.retire_device(p,LIE_GDN_CYCLE_INTEGERS,dev[i],NULL)==LIE_OK);
    }
    void *last=host[1].data;
    assert(f.acquire(p,LIE_GDN_CYCLE_COMMIT_COUNTS,12,&host[0],&dev[0],NULL)==LIE_OK && host[0].data==last && p->pinned_cached_bytes==32);
    assert(f.retire_host(p,LIE_GDN_CYCLE_COMMIT_COUNTS,host[0],NULL)==LIE_OK);
    assert(f.retire_device(p,LIE_GDN_CYCLE_COMMIT_COUNTS,dev[0],NULL)==LIE_OK);
    for(unsigned i=0;i<128;++i)if(p->pinned[i].data) {
        lie_cuda_qwen_gdn_status *tail=(lie_cuda_qwen_gdn_status *)((char *)p->pinned[i].data+p->pinned[i].bytes-4u);
        assert(lie_cuda_qwen_gdn_snapshot(p,tail,NULL)==LIE_INVALID);
        assert(lie_cuda_qwen_gdn_hold(p,(lie_cuda_qwen_gdn_view *)tail,NULL)==LIE_INVALID);
    }
}
#ifndef LIE_QWEN_GDN_FIXTURE_MAIN
#define LIE_QWEN_GDN_FIXTURE_MAIN main
#endif
int LIE_QWEN_GDN_FIXTURE_MAIN(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--oracle")) {original_oracle(configuration());return 0;}
    if(argc==2 && !strcmp(argv[1],"--tables-oracle")) {
        lie_qwen_mlx_config c=configuration();lie_cuda_qwen_gdn_options o=gdn_options();
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,&c);lie_cuda_qwen_gdn *p=NULL;
        assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);emit_tables=1;replay(p);cleanup(&p,&g,&m);return 0;
    }
    assert(argc==1);
    lie_qwen_mlx_config c=configuration();lie_cuda_qwen_gdn_options o=gdn_options();lie_cuda_qwen_gdn_sizes z;
    assert(lie_cuda_qwen_gdn_plan(&c,&o,&z,NULL)==LIE_OK && z.core.layers==36 && z.nk==16 && z.nv==48);
    for(unsigned kind=0;kind<3;++kind) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,&c);lie_cuda_qwen_gdn *p=NULL;lie_cuda_qwen_gdn_options small=o;
        if(kind==0)small.device_budget_bytes=z.fixed_device_bytes+z.transient_y_max_bytes+
            2u*(z.fields.bytes[LIE_GDN_CYCLE_INTEGERS]+z.fields.bytes[LIE_GDN_CYCLE_POINTERS]+z.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS])-1;
        if(kind==1)small.pinned_budget_bytes=z.pinned_bytes-1;
        if(kind==2)small.metadata_budget_bytes=z.metadata_bytes-1;
        calls=0;assert(lie_cuda_qwen_gdn_create(&c,&small,m,g,&p,NULL)==LIE_RESOURCE_LIMIT && !p && !calls);
        cleanup(&p,&g,&m);
    }
    lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,&c);lie_cuda_qwen_gdn *p=NULL;
    calls=0;uint32_t before_sync=syncs;assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);uint32_t create_calls=calls;
    assert(syncs==before_sync && p->stream==g->stream && !p->fields.buffers[LIE_GDN_CYCLE_Y].data);
    factories_refusals(p);
    lie_cuda_qwen_gdn_status st;assert(lie_cuda_qwen_gdn_snapshot(p,&st,NULL)==LIE_OK && st.owned_allocations==5);
    assert(p->fields.buffers[LIE_GDN_CYCLE_PROJECTION].data==g->roles[0]->tensors[LIE_QWB_PROJ].data);
    assert(p->fields.buffers[LIE_GDN_CYCLE_OUT].data==g->roles[0]->tensors[LIE_QWB_GOUT].data);
    assert(p->fields.buffers[LIE_GDN_CYCLE_XS].data==g->roles[0]->tensors[LIE_QWB_GXS].data);
    pthread_t worker;assert(!pthread_create(&worker,NULL,foreign_gdn,p));assert(!pthread_join(worker,NULL));
    device=1;lie_cuda_qwen_gdn_status untouched;memset(&untouched,0x5a,sizeof(untouched));lie_cuda_qwen_gdn_status saved=untouched;
    assert(lie_cuda_qwen_gdn_snapshot(p,&untouched,NULL)==LIE_WRONG_OWNER && !memcmp(&saved,&untouched,sizeof(saved)));device=0;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)for(unsigned id=0;id<LIE_QWB_COUNT;++id)if(g->roles[role]->tensors[id].data) {
        assert(lie_cuda_qwen_gdn_snapshot(p,g->roles[role]->tensors[id].data,NULL)==LIE_INVALID);
        assert(lie_cuda_qwen_gdn_hold(p,g->roles[role]->tensors[id].data,NULL)==LIE_INVALID);
    }
    lie_cuda_qwen_gdn_view v;assert(lie_cuda_qwen_gdn_hold(p,&v,NULL)==LIE_OK);
    assert(lie_cuda_qwen_gdn_close(&p,NULL)==LIE_INVALID && p && syncs==before_sync);
    assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_INVALID && g);
    assert(lie_cuda_memory_close(&m,NULL)==LIE_INVALID && m);assert(lie_cuda_qwen_gdn_release(p,NULL)==LIE_OK);
    replay(p);assert(factory_requests==72 && table_uploads==6);calls=0;assert(lie_cuda_qwen_gdn_close(&p,NULL)==LIE_OK);uint32_t close_calls=calls;
    assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_OK);clean(&m);
    for(uint32_t at=1;at<=create_calls;++at) {
        m=memory();g=group(m,&c);p=NULL;calls=0;fail_at=at;
        assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)!=LIE_OK);cleanup(&p,&g,&m);
    }
    for(uint32_t at=1;at<=close_calls;++at) {
        m=memory();g=group(m,&c);p=NULL;assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);replay(p);calls=0;fail_at=at;
        assert(lie_cuda_qwen_gdn_close(&p,NULL)!=LIE_OK && p);cleanup(&p,&g,&m);
    }
    table_faults(&c,&o);
    m=memory();g=group(m,&c);p=NULL;assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);pinned_bins(p);cleanup(&p,&g,&m);
    printf("HOST shared original GDN: five Scratch allocations, borrowed model window, exact-row native Y factory, two reordered full-layer rounds, %u create/%u close faults; no GPU/model inference\n",create_calls,close_calls);
    return 0;
}
