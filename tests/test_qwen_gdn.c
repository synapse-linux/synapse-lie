/* SPDX-License-Identifier: MIT */
/* Reuse the metadata-only CUDA endpoint and actual shared buffer/pool owners.
 * No DEVICE payload is allocated/dereferenced or numerically emulated. */
#define main prior_buffers_fixture_main
#include "test_qwen_buffers.c"
#undef main
#include "cuda_qwen_gdn_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include "lie/cuda_window_shift.h"
static unsigned numeric,not_ready,factory_requests;
static uint64_t requested_y;
static uint32_t *status_destination;
static lie_cuda_qwen_gdn *observed;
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
    if(kind==cudaMemcpyHostToDevice)assert(inside(dst,bytes));
    else {assert(kind==cudaMemcpyDeviceToHost && bytes==4 && inside(src,bytes));status_destination=dst;}
    ++queued;return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {assert(event && stream==compute_stream);return fault()?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t event) {
    assert(event);if(fault())return cudaErrorUnknown;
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
    if(a->kind==LIE_GDN_IO_BACK)assert(a->buffers[LIE_GDN_IO_Y].data==observed->cycle->temporary_y.data &&
        a->buffers[LIE_GDN_IO_Y].bytes==requested_y);
    ++numeric;++queued;return LIE_OK;
}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a,lie_error *e) {
    lie_cuda_gdn_tree_sizes z;assert(lie_cuda_gdn_tree_validate(a,&z,e)==LIE_OK && numeric%3u==1u);
    assert(a->buffers[LIE_GDN_TREE_Y].data==observed->cycle->temporary_y.data && inside(a->buffers[LIE_GDN_TREE_Y].data,z.bytes[LIE_GDN_TREE_Y]));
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
    for(unsigned round=0;round<2;++round) {
        lie_pending_rows_input first[]={{1,2},{2,3},{3,1}},second[]={{3,1},{1,1},{2,2}};lie_pending_rows_ticket ticket;
        assert(lie_pending_rows_begin(v.core,round?second:first,3,&ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_begin(v.cycle,ticket,(lie_cuda_span){states,sizeof(states)},NULL)==LIE_OK);
        uint32_t before_sync=syncs;numeric=0;
        for(unsigned li=0;li<p->sizes.core.layers;++li) {
            lie_cuda_gdn_cycle_weights w={{fake(4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u),4u*(2u*p->sizes.nk+p->sizes.nv)*128u*2u},
                {fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(p->sizes.nv*4u),p->sizes.nv*4u},{fake(256),256},1e-6f};
            lie_cuda_gdn_round_args a;assert(lie_cuda_gdn_cycle_layer(v.cycle,ticket,li,&w,&a,NULL)==LIE_OK);
            assert(!a.tree.buffers[LIE_GDN_TREE_Y].data && a.front.rows==(round?4u:6u));
            if(round)assert(a.tree.pending_nodes==6 && a.tree.pending_width==2);
            assert(lie_cuda_gdn_cycle_enqueue(v.cycle,ticket,li,&a,(lie_cuda_span){0},NULL)==LIE_OK);
            assert(!v.cycle->temporary_y.data && !v.fields.buffers[LIE_GDN_CYCLE_Y].data);
        }
        assert(syncs==before_sync && numeric==p->sizes.core.layers*3u);
        assert(lie_cuda_gdn_cycle_seal(v.cycle,ticket,(lie_cuda_span){status,4},LIE_PENDING_EXECUTED,NULL)==LIE_OK);
        uint32_t done=9;not_ready=1;assert(lie_cuda_gdn_cycle_poll(v.cycle,ticket,&done,NULL)==LIE_OK && !done);
        assert(lie_cuda_gdn_cycle_poll(v.cycle,ticket,&done,NULL)==LIE_OK && done);
        assert(lie_cuda_qwen_gdn_release(p,NULL)==LIE_OK);
        uint32_t no_wait=syncs;lie_cuda_qwen_gdn *still=p;
        assert(lie_cuda_qwen_gdn_close(&still,NULL)==LIE_INVALID && still==p && syncs==no_wait);
        assert(lie_cuda_qwen_gdn_hold(p,&v,NULL)==LIE_OK);
        int32_t kept[]={1,2,0};if(round)kept[0]=kept[1]=0;lie_cuda_gdn_cycle_commit commit;
        assert(lie_cuda_gdn_cycle_accept_begin(v.cycle,ticket,kept,3,&commit,NULL)==LIE_OK);
        assert(commit.projection.data==p->window.tensors[LIE_QWB_PROJ].data);
        assert(lie_cuda_gdn_cycle_accept_convolution(v.cycle,ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_seal(v.cycle,ticket,(lie_cuda_span){status,4},NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_poll(v.cycle,ticket,&done,NULL)==LIE_OK && done);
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
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--oracle")) {original_oracle(configuration());return 0;}
    assert(argc==1);
    lie_qwen_mlx_config c=configuration();lie_cuda_qwen_gdn_options o=gdn_options();lie_cuda_qwen_gdn_sizes z;
    assert(lie_cuda_qwen_gdn_plan(&c,&o,&z,NULL)==LIE_OK && z.core.layers==36 && z.nk==16 && z.nv==48);
    for(unsigned kind=0;kind<3;++kind) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,&c);lie_cuda_qwen_gdn *p=NULL;lie_cuda_qwen_gdn_options small=o;
        if(kind==0)small.device_budget_bytes=z.fixed_device_bytes+z.transient_y_max_bytes-1;
        if(kind==1)small.pinned_budget_bytes=z.pinned_bytes-1;
        if(kind==2)small.metadata_budget_bytes=z.metadata_bytes-1;
        calls=0;assert(lie_cuda_qwen_gdn_create(&c,&small,m,g,&p,NULL)==LIE_RESOURCE_LIMIT && !p && !calls);
        cleanup(&p,&g,&m);
    }
    lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=group(m,&c);lie_cuda_qwen_gdn *p=NULL;
    calls=0;uint32_t before_sync=syncs;assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);uint32_t create_calls=calls;
    assert(syncs==before_sync && p->stream==g->stream && !p->fields.buffers[LIE_GDN_CYCLE_Y].data);
    lie_cuda_qwen_gdn_status st;assert(lie_cuda_qwen_gdn_snapshot(p,&st,NULL)==LIE_OK && st.owned_allocations==8);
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
    replay(p);assert(factory_requests==72);calls=0;assert(lie_cuda_qwen_gdn_close(&p,NULL)==LIE_OK);uint32_t close_calls=calls;
    assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_OK);clean(&m);
    for(uint32_t at=1;at<=create_calls;++at) {
        m=memory();g=group(m,&c);p=NULL;calls=0;fail_at=at;
        assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)!=LIE_OK);cleanup(&p,&g,&m);
    }
    for(uint32_t at=1;at<=close_calls;++at) {
        m=memory();g=group(m,&c);p=NULL;assert(lie_cuda_qwen_gdn_create(&c,&o,m,g,&p,NULL)==LIE_OK);calls=0;fail_at=at;
        assert(lie_cuda_qwen_gdn_close(&p,NULL)!=LIE_OK && p);cleanup(&p,&g,&m);
    }
    printf("HOST shared original GDN: five Scratch allocations, borrowed model window, exact-row native Y factory, two reordered full-layer rounds, %u create/%u close faults; no GPU/model inference\n",create_calls,close_calls);
    return 0;
}
