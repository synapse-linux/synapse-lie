/* SPDX-License-Identifier: MIT */
/* Actual original startup over inert CUDA endpoints. No model arithmetic. */
#define LIE_QWEN_GDN_FIXTURE_MAIN prior_gdn_fixture_main
#define cudaMemsetAsync prior_slots_memset
#include "test_qwen_gdn.c"
#undef cudaMemsetAsync
#include "cuda_qwen_slots_internal.h"
static struct { void *data;uint64_t bytes;uint32_t zeros; } requests[8192];
static unsigned request_count,record_requests;
lie_status __real_lie_cuda_memory_allocate(lie_cuda_memory *,uint64_t,void **,lie_error *);
lie_status __wrap_lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t n,void **out,lie_error *e) {
    lie_status r=__real_lie_cuda_memory_allocate(m,n,out,e);
    if(r==LIE_OK && record_requests) {assert(request_count<8192);requests[request_count].data=*out;requests[request_count].bytes=n;requests[request_count++].zeros=0;}
    return r;
}
cudaError_t cudaMemsetAsync(void *p,int value,size_t n,cudaStream_t stream) {
    cudaError_t r=prior_slots_memset(p,value,n,stream);
    if(r==cudaSuccess && record_requests)for(unsigned i=0;i<request_count;++i)if(requests[i].data==p && requests[i].bytes==n)++requests[i].zeros;
    return r;
}
static lie_cuda_memory *slots_memory(void) {
    lie_cuda_memory_options o={1,sizeof(o),{1,sizeof(lie_cache_pool_options),4096,256,UINT64_C(64)<<30},UINT64_MAX};
    lie_cuda_memory *m=NULL;assert(lie_cuda_memory_create(&o,&m,NULL)==LIE_OK);return m;
}
static lie_cuda_qwen_slots_options slots_options(void) {
    return (lie_cuda_qwen_slots_options){1,sizeof(lie_cuda_qwen_slots_options),5,6,2048,262144,8,1,UINT64_MAX,UINT64_MAX,UINT64_MAX};
}
static void slots_cleanup(lie_cuda_qwen_slots **p,lie_cuda_memory **m) {
    fail_at=0;lie_error e;lie_status r=lie_cuda_qwen_slots_close(p,&e);
    if(r!=LIE_OK)fprintf(stderr,"Original slots cleanup: status %u: %s\n",r,e.message);
    assert(r==LIE_OK && !*p);clean(m);
}
static unsigned emitted,first_request,next_request;
static void emit_tensor(const char *name,const lie_cuda_qwen_slot_tensor *t,lie_cuda_span v) {
    unsigned index=UINT32_MAX;
    if(t->bytes) {
        for(unsigned i=0;i<request_count;++i)if(requests[i].data==v.data) {assert(index==UINT32_MAX);index=i;}
        assert(index!=UINT32_MAX && requests[index].bytes==t->bytes && v.bytes==t->bytes && requests[index].zeros==t->zero);
        if(!emitted)first_request=index;
        assert(index==next_request);++next_request;
    } else assert(!v.data && !v.bytes);
    printf("%s{\"name\":\"%s\",\"dtype\":%u,\"zero\":%u,\"bytes\":%llu,\"shape\":[",emitted++?",":"",name,t->dtype,t->zero,(unsigned long long)t->bytes);
    for(unsigned j=0;j<t->rank;++j)printf("%s%u",j?",":"",t->shape[j]);
    printf("]}");
}
static void emit_cache(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_span *v,const char *prefix,unsigned plane) {
    uint32_t cap=o->capacity<256?o->capacity:256;
    lie_cuda_qwen_slot_tensor t={.rank=3,.shape={cap,c->kv_heads,c->head_dim},.dtype=o->kv_bits==8?LIE_QS_I8:o->kv_bits==4?LIE_QS_U8:LIE_QS_BF16,.zero=1,.bytes=v->bytes};
    if(plane<2 && o->kv_bits==4)t.shape[2]/=2;
    if(plane==2 || plane==3) {t.dtype=LIE_QS_F16;if(o->kv_bits)t.shape[2]/=32;else {t.rank=1;t.shape[0]=1;}}
    if(plane>=4) {t.rank=2;t.dtype=LIE_QS_BF16;t.shape[0]=plane==5?(cap+c->index_ratio-1)/c->index_ratio:cap;t.shape[1]=c->index_dim;}
    const char *names[]={"k","v","ks","vs","ik","pooled"};char name[80];snprintf(name,sizeof(name),"%s%s",prefix,names[plane]);emit_tensor(name,&t,*v);
}
static void emit_state(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_qwen_slots *p,unsigned slot) {
    const lie_cuda_qwen_slot_layout *s=&p->layout.state;lie_cuda_qwen_slot_view *v=p->views+slot;char name[80];
    printf("%s{\"tensors\":[",slot?",":"");emitted=0;
    for(unsigned i=0;i<request_count;++i)if(requests[i].data==v->pos.data)next_request=i;
    emit_tensor("pos_dev",&s->pos,v->pos);emit_tensor("rope_delta_dev",&s->rope_delta,v->rope_delta);
    emit_tensor("conv",&s->conv,v->conv);emit_tensor("rec",&s->rec,v->rec);
    const char *names[]={"k","v","g","b"};
    for(unsigned li=0;li<s->linear_layers;++li)for(unsigned j=0;j<4;++j) {snprintf(name,sizeof(name),"scratch.%u.%s",li,names[j]);emit_tensor(name,&s->scratch[li][j],v->scratch[li][j]);}
    for(unsigned li=0;li<s->attention_layers;++li)for(unsigned j=0;j<4;++j) {snprintf(name,sizeof(name),"kc.%u.",li);emit_cache(c,o,&v->cache[li][j],name,j);}
    for(unsigned li=0;li<s->attention_layers;++li) {snprintf(name,sizeof(name),"ikc.%u.",li);emit_cache(c,o,&v->cache[li][4],name,4);}
    for(unsigned li=0;li<s->attention_layers;++li) {snprintf(name,sizeof(name),"pooled.%u.",li);emit_cache(c,o,&v->cache[li][5],name,5);}
    emit_tensor("ple_tail",&s->ple_tail,v->ple_tail);emit_tensor("mtp_pos",&s->mtp_pos,v->mtp_pos);
    if(s->has_mtp)for(unsigned j=0;j<6;++j)emit_cache(c,o,&v->head_cache[j],"mtp.",j);
    printf("],\"requests\":%u,\"history\":[",next_request-first_request);
    for(unsigned j=0;j<s->history_rows;++j)printf("%s%lld",j?",":"",(long long)v->history[j]);
    printf("],\"cur\":[");for(unsigned j=0;j<s->linear_layers;++j)printf("%s%u",j?",":"",v->cur[j]);printf("]}");
}
static void slots_oracle(lie_qwen_mlx_config c) {
    uint32_t capacities[]={1,256,262144,1048576};
    for(unsigned geom=0;geom<2;++geom)for(unsigned bits=0;bits<3;++bits)for(unsigned head=0;head<2;++head)for(unsigned ci=0;ci<4;++ci) {
        c.key_heads=geom?16:8;c.value_heads=geom?48:24;c.mtp_layers=head;
        lie_cuda_qwen_slots_options o=slots_options();o.kv_bits=bits==0?0:bits==1?8:4;o.capacity=capacities[ci];o.slots=ci==0?1:5;
        lie_cuda_memory *m=slots_memory();lie_cuda_qwen_slots *p=NULL;request_count=0;record_requests=1;
        assert(lie_cuda_qwen_slots_create(&c,&o,m,&p,NULL)==LIE_OK);record_requests=0;
        printf("{\"capacity\":%u,\"slots\":%u,\"kv_bits\":%u,\"nk\":%u,\"nv\":%u,\"has_mtp\":%u,\"config\":{\"hidden\":%u,\"streams\":%u,\"ple_kernel\":%u,\"ngram_size\":%u,\"eos\":%u,\"kv_heads\":%u,\"head_dim\":%u,\"index_dim\":%u,\"index_ratio\":%u},\"kinds\":[",
            o.capacity,o.slots,o.kv_bits,c.key_heads,c.value_heads,head,c.hidden,c.hc_streams,c.ple_kernel,c.ngram_size,c.ple_eos,c.kv_heads,c.head_dim,c.index_dim,c.index_ratio);
        for(unsigned li=0;li<c.layers;++li)printf("%s%u",li?",":"",c.layer_types[li]);
        printf("],\"fixed_bytes\":%llu,\"initial_state_bytes\":%llu,\"accounted_cache_bytes\":%llu,\"states\":[",
            (unsigned long long)p->layout.state.fixed_bytes,(unsigned long long)p->layout.state.initial_bytes,(unsigned long long)p->layout.state.accounted_cache_bytes);
        for(unsigned slot=0;slot<o.slots;++slot)emit_state(&c,&o,p,slot);
        printf("]}\n");slots_cleanup(&p,&m);
    }
}
static void *foreign_slots(void *ctx) {
    lie_cuda_qwen_slots *p=ctx;lie_cuda_qwen_slots_view v;unsigned before=calls;
    assert(lie_cuda_qwen_slots_hold(p,&v,NULL)==LIE_WRONG_OWNER && calls==before);return NULL;
}
int main(int argc,char **argv) {
    lie_qwen_mlx_config c=configuration();
    if(argc==2 && !strcmp(argv[1],"--oracle")) {slots_oracle(c);return 0;}
    assert(argc==1);
    lie_cuda_qwen_slots_options o=slots_options();lie_cuda_qwen_slots_layout z;
    assert(lie_cuda_qwen_slots_plan(&c,&o,&z,NULL)==LIE_OK && z.state.rows==7 && z.state.linear_layers==36 && z.state.attention_layers==12);
    lie_cuda_memory *m=slots_memory();lie_cuda_qwen_slots *p=NULL;
    for(unsigned kind=0;kind<3;++kind) {
        lie_cuda_qwen_slots_options bad=o;
        if(kind==0)bad.device_budget_bytes=z.admitted_device_bytes-1;
        if(kind==1)bad.pinned_budget_bytes=z.pinned_bytes-1;
        if(kind==2)bad.metadata_budget_bytes=z.metadata_bytes-1;
        calls=0;assert(lie_cuda_qwen_slots_create(&c,&bad,m,&p,NULL)==LIE_RESOURCE_LIMIT && !p && !calls);
    }
    unsigned before=syncs;assert(lie_cuda_qwen_slots_create(&c,&o,m,&p,NULL)==LIE_OK && syncs==before && streams==1);
    lie_cuda_memory_status ms;assert(lie_cuda_memory_snapshot(m,&ms,NULL)==LIE_OK && ms.pool.requested_bytes==z.initial_device_bytes);
    lie_cuda_qwen_slots_view v;assert(lie_cuda_qwen_slots_hold(p,&v,NULL)==LIE_OK && v.states[0].conv.bytes==z.state.conv.bytes && v.states[0].rec.bytes==z.state.rec.bytes);
    for(unsigned slot=0;slot<5;++slot) {
        assert(v.states[slot].history && v.states[slot].pos.data && v.states[slot].rope_delta.data && v.states[slot].mtp_pos.data);
        for(unsigned li=0;li<36;++li) {assert(!v.states[slot].cur[li]);for(unsigned j=0;j<4;++j)assert(v.states[slot].scratch[li][j].bytes==z.state.scratch[li][j].bytes);}
        for(unsigned j=0;j<z.state.history_rows;++j)assert(v.states[slot].history[j]==c.ple_eos);
        if(slot)assert(v.states[slot].conv.data!=v.states[slot-1].conv.data && v.states[slot].rec.data!=v.states[slot-1].rec.data);
    }
    assert(lie_cuda_qwen_slots_close(&p,NULL)==LIE_INVALID && syncs==before);
    assert(lie_cuda_qwen_slots_hold(p,(lie_cuda_qwen_slots_view *)&p->layout,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen_slots_snapshot(p,(lie_cuda_qwen_slots_status *)v.states[4].rec.data,NULL)==LIE_INVALID);
    device=1;assert(lie_cuda_qwen_slots_release(p,NULL)==LIE_WRONG_OWNER);device=0;
    pthread_t t;assert(!pthread_create(&t,NULL,foreign_slots,p) && !pthread_join(t,NULL));
    assert(lie_cuda_qwen_slots_release(p,NULL)==LIE_OK);
    assert(lie_pending_rows_add(v.gdn.core,1,NULL)==LIE_OK);lie_pending_rows_input in={1,1};lie_pending_rows_ticket ticket;
    assert(lie_pending_rows_begin(v.gdn.core,&in,1,&ticket,NULL)==LIE_OK);
    assert(lie_cuda_qwen_slots_close(&p,NULL)==LIE_INVALID && syncs==before && p->constructed_slots==5);
    assert(lie_pending_rows_cancel(v.gdn.core,ticket,NULL)==LIE_OK);
    assert(lie_pending_rows_seal(v.gdn.core,ticket,NULL)==LIE_OK);
    assert(cudaStreamSynchronize(v.stream)==cudaSuccess);
    assert(lie_pending_rows_complete(v.gdn.core,ticket,LIE_PENDING_SUPPRESSED,NULL)==LIE_OK);
    assert(lie_pending_rows_discard(v.gdn.core,ticket,NULL)==LIE_OK);slots_cleanup(&p,&m);
    /* Exhaust all creation/close endpoint failures for a small real mixed
     * two-State composition; the full five-State layout above is separate. */
    c.layers=2;c.layer_types[0]=LIE_QWEN_LINEAR;c.layer_types[1]=LIE_QWEN_ATTENTION;o.slots=2;o.capacity=256;
    m=slots_memory();calls=0;assert(lie_cuda_qwen_slots_create(&c,&o,m,&p,NULL)==LIE_OK);unsigned create_calls=calls;
    calls=0;assert(lie_cuda_qwen_slots_close(&p,NULL)==LIE_OK);unsigned close_calls=calls;clean(&m);
    for(unsigned n=1;n<=create_calls;++n) {
        m=slots_memory();calls=0;fail_at=n;assert(lie_cuda_qwen_slots_create(&c,&o,m,&p,NULL)!=LIE_OK);fail_at=0;
        if(p) {lie_cuda_qwen_slots_status st;assert(lie_cuda_qwen_slots_snapshot(p,&st,NULL)==LIE_OK && st.failed);}
        slots_cleanup(&p,&m);
    }
    for(unsigned n=1;n<=close_calls;++n) {
        m=slots_memory();assert(lie_cuda_qwen_slots_create(&c,&o,m,&p,NULL)==LIE_OK);calls=0;fail_at=n;
        assert(lie_cuda_qwen_slots_close(&p,NULL)!=LIE_OK && p);fail_at=0;slots_cleanup(&p,&m);
    }
    printf("Original five-State startup: contiguous CONV/REC, 7-row scratch, base/tail/position/head order, shared queue, %u creation/%u close faults PASS; HOST metadata only\n",create_calls,close_calls);
    return 0;
}
