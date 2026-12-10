/* SPDX-License-Identifier: MIT */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cuda_gdn_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Lifecycle/event simulator: it only copies metadata/status bytes and records
 * submission ordering. Numerical callbacks never read/write model operands. */
static unsigned cuda_calls,numerical_calls,fail_stage=UINT_MAX,fail_drain,fail_free,not_ready,fail_event;
static unsigned fail_query,fail_host,fail_event_create,fail_event_destroy,copy_calls,fail_copy=UINT_MAX;
static unsigned window_calls,fail_window;
static unsigned separate_fields,transient_y,factory_acquires,factory_retires,fail_acquire,fail_retire,partial_acquire;
static uint64_t last_y_bytes;
static lie_cuda_span live_y;
static lie_cuda_span reported_y;
static unsigned bad_y;
static int current_device;
static struct {void *destination;const void *source;size_t bytes;} pending[32];
static unsigned pending_count;
static void copied(void) {for(unsigned i=0;i<pending_count;++i)memcpy(pending[i].destination,pending[i].source,pending[i].bytes);pending_count=0;}
const char *cudaGetErrorString(cudaError_t code) {(void)code;return "Simulated CUDA lifecycle failure";}
cudaError_t cudaGetDevice(int *out) {++cuda_calls;*out=current_device;return cudaSuccess;}
cudaError_t cudaMallocHost(void **out,size_t bytes) {++cuda_calls;if(fail_host)return cudaErrorUnknown;*out=malloc(bytes);return *out?cudaSuccess:cudaErrorUnknown;}
cudaError_t cudaFreeHost(void *host) {++cuda_calls;if(fail_free)return cudaErrorUnknown;free(host);return cudaSuccess;}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t stream) {
    ++cuda_calls;assert(stream==(void *)16 && (kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToHost));
    if(copy_calls++==fail_copy)return cudaErrorUnknown;
    assert(pending_count<32);pending[pending_count].destination=dst;pending[pending_count].source=src;pending[pending_count++].bytes=bytes;return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {++cuda_calls;assert(flags==cudaEventDisableTiming);if(fail_event_create)return cudaErrorUnknown;*out=malloc(1);return *out?cudaSuccess:cudaErrorUnknown;}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {++cuda_calls;assert(event && stream==(void *)16);return fail_event?cudaErrorUnknown:cudaSuccess;}
cudaError_t cudaEventQuery(cudaEvent_t event) {++cuda_calls;assert(event);if(fail_query)return cudaErrorUnknown;if(not_ready){--not_ready;return cudaErrorNotReady;}copied();return cudaSuccess;}
cudaError_t cudaEventDestroy(cudaEvent_t event) {++cuda_calls;if(fail_event_destroy)return cudaErrorUnknown;free(event);return cudaSuccess;}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {++cuda_calls;assert(stream==(void *)16);if(fail_drain)return cudaErrorUnknown;copied();return cudaSuccess;}
static lie_status prepare(lie_cuda_gdn_tree_launch *out,lie_error *error) {
    (void)error;*out=(lie_cuda_gdn_tree_launch){1,sizeof(*out),0,INT_MAX,65535,65535,65536};return LIE_OK;
}
lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *out,lie_error *error) {return prepare(out,error);}
lie_status lie_cuda_gdn_tree_prepare(lie_cuda_gdn_tree_launch *out,lie_error *error) {return prepare(out,error);}
lie_status lie_cuda_window_shift_prepare(lie_cuda_window_shift_launch *out,lie_error *error) {
    (void)error;*out=(lie_cuda_window_shift_launch){1,sizeof(*out),0,INT_MAX,65535,65535,128};return LIE_OK;
}
lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *a,lie_error *error) {
    lie_cuda_window_shift_sizes sizes;assert(lie_cuda_window_shift_validate(a,&sizes,error)==LIE_OK);
    assert(a->taps==3 && a->layers==2 && a->streams==3 &&
           a->row_stride==(a->channels==5120u?8240u:16480u));
    ++window_calls;return fail_window?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status submitted(unsigned stage) {
    assert(numerical_calls%3u==stage);return numerical_calls++==fail_stage?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *a,lie_error *e) {(void)e;return submitted(a->kind==LIE_GDN_IO_FRONT?0:2);}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span guard,lie_error *e) {assert(guard.data);return lie_cuda_gdn_io_enqueue(a,e);}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *a,lie_error *e) {(void)a;(void)e;return submitted(1);}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a,lie_cuda_span guard,lie_error *e) {assert(guard.data);return lie_cuda_gdn_tree_enqueue(a,e);}
typedef struct {
    lie_pending_rows *core;lie_cuda_gdn_cycle *cycle;lie_cuda_gdn_cycle_sizes sizes;
    lie_pending_rows_ticket ticket;lie_cuda_span arena;
    lie_cuda_gdn_cycle_fields fields;lie_cuda_gdn_cycle_fields_sizes field_sizes;
    lie_cuda_span conv[3][2],state[3][2];lie_cuda_gdn_pending_state states[3];
    uint32_t final,guard;
} fixture;
static lie_cuda_span memory(unsigned bank,unsigned index,uint64_t bytes) {
    return (lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x100000000)+bank*UINT64_C(0x100000000)+index*UINT64_C(0x4000000)),bytes};
}
static lie_cuda_gdn_cycle_weights weights(unsigned nv) {
    unsigned nk=nv/3u;return (lie_cuda_gdn_cycle_weights){memory(10,0,(2u*nk+nv)*128u*4u*2u),
        memory(10,1,nv*4u),memory(10,2,nv*4u),memory(10,3,256u),1e-6f,LIE_GDN_TENSORFOLD};
}
static lie_cuda_span host(const void *data,size_t bytes) {return (lie_cuda_span){(void *)data,bytes};}
static lie_pending_rows_status status(fixture *f) {
    lie_pending_rows_status s;assert(lie_pending_rows_snapshot(f->core,&s,NULL)==LIE_OK);return s;
}
static lie_status acquire_y(void *ctx,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    (void)e;fixture *f=ctx;++factory_acquires;
    assert(!live_y.data && numerical_calls%3u==1u && bytes<=f->field_sizes.bytes[LIE_GDN_CYCLE_Y]);
    lie_cuda_gdn_round_args untouched;lie_cuda_gdn_cycle_weights w=weights(f->cycle->nv);unsigned before=cuda_calls;
    assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,0,&w,&untouched,NULL)==LIE_INVALID && cuda_calls==before);
    if(fail_acquire && !partial_acquire)return LIE_RESOURCE_LIMIT;
    if(bad_y==1)return LIE_OK;
    live_y=host(aligned_alloc(256,(size_t)((bytes+255u)&~UINT64_C(255))),bytes);assert(live_y.data);
    last_y_bytes=bytes;*out=live_y;
    if(bad_y==2)--out->bytes;
    if(bad_y==3)out->data=(char *)out->data+1;
    if(bad_y==4)out->data=(void *)(uintptr_t)(UINTPTR_MAX-1u);
    if(bad_y==5)out->data=(char *)f->fields.buffers[LIE_GDN_CYCLE_PROJECTION].data+f->field_sizes.bytes[LIE_GDN_CYCLE_PROJECTION];
    if(bad_y==6)out->data=f->state[0][0].data;
    if(bad_y==7)out->data=&f->guard;
    reported_y=*out;
    return fail_acquire?LIE_RESOURCE_LIMIT:LIE_OK;
}
static lie_status retire_y(void *ctx,lie_cuda_span y,lie_error *e) {
    (void)e;fixture *f=ctx;++factory_retires;assert(y.data==reported_y.data && y.bytes==reported_y.bytes);
    assert(numerical_calls%3u==0 || f->cycle->round.phase==LIE_GDN_CYCLE_FAILED);
    if(fail_retire)return LIE_BACKEND_FAILED;
    free(live_y.data);live_y=(lie_cuda_span){0};return LIE_OK;
}
static void allocate(fixture *f,unsigned nv,const lie_pending_rows_options *o) {
    assert(lie_cuda_gdn_cycle_plan(o,nv/3u,nv,&f->sizes,NULL)==LIE_OK);
    if(!separate_fields) {
        f->arena=host(aligned_alloc(256,(size_t)((f->sizes.device_bytes+255u)&~UINT64_C(255))),f->sizes.device_bytes);
        assert(f->arena.data);return;
    }
    assert(lie_cuda_gdn_cycle_fields_plan(o,nv/3u,nv,&f->field_sizes,NULL)==LIE_OK);
    assert(f->field_sizes.pinned_bytes==f->sizes.pinned_bytes && f->field_sizes.metadata_bytes==f->sizes.metadata_bytes);
    uint64_t sum=0;
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        uint64_t bytes=f->field_sizes.bytes[i]+256u;sum+=f->field_sizes.bytes[i];
        if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
        f->fields.buffers[i]=host(aligned_alloc(256,(size_t)((bytes+255u)&~UINT64_C(255))),bytes);
        assert(f->fields.buffers[i].data);
    }
    assert(sum==f->field_sizes.device_bytes && sum<=f->sizes.device_bytes);
}
static lie_status construct(fixture *f,unsigned nv,void *stream,uint64_t metadata,uint64_t pinned) {
    if(!separate_fields)return lie_cuda_gdn_cycle_create(f->core,nv/3u,nv,f->arena,stream,metadata,pinned,&f->cycle,NULL);
    lie_cuda_gdn_cycle_fields copied_fields=f->fields;
    lie_cuda_gdn_y_factory factory={1,sizeof(factory),f,acquire_y,retire_y};
    lie_status r=transient_y?lie_cuda_gdn_cycle_create_factory(f->core,nv/3u,nv,&copied_fields,&factory,stream,metadata,pinned,&f->cycle,NULL):
        lie_cuda_gdn_cycle_create_fields(f->core,nv/3u,nv,&copied_fields,stream,metadata,pinned,&f->cycle,NULL);
    memset(&factory,0,sizeof(factory));
    memset(&copied_fields,0,sizeof(copied_fields));
    if(f->cycle)assert(!memcmp(&f->cycle->round.fields,&f->fields,sizeof(f->fields)));
    return r;
}
static void fields_create_refusals(fixture *f,unsigned nv) {
    if(!separate_fields)return;
    unsigned before=cuda_calls;
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
        lie_cuda_span saved=f->fields.buffers[i];
        f->fields.buffers[i].bytes=f->field_sizes.bytes[i]-1u;
        assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
        f->fields.buffers[i]=saved;f->fields.buffers[i].data=(char *)saved.data+1;
        assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
        f->fields.buffers[i]=saved;f->fields.buffers[i].bytes=UINT64_MAX;
        assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
        f->fields.buffers[i]=saved;f->fields.buffers[i].data=f->core;
        assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
        f->fields.buffers[i]=saved;f->fields.buffers[i].data=&f->cycle;
        assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
        f->fields.buffers[i]=saved;
        for(unsigned j=0;j<i;++j) {
            if(transient_y && j==LIE_GDN_CYCLE_Y)continue;
            f->fields.buffers[i].data=f->fields.buffers[j].data;
            assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
            f->fields.buffers[i]=saved;
            /* Even a loan's unused backing suffix must be disjoint. */
            f->fields.buffers[i].data=(char *)f->fields.buffers[j].data+f->field_sizes.bytes[j];
            assert(construct(f,nv,(void *)16,SIZE_MAX,SIZE_MAX)==LIE_INVALID && !f->cycle);
            f->fields.buffers[i]=saved;
        }
    }
    assert(lie_cuda_gdn_cycle_create_fields(f->core,nv/3u,nv,NULL,(void *)16,SIZE_MAX,SIZE_MAX,&f->cycle,NULL)==LIE_INVALID);
    assert(cuda_calls==before && !status(f).holds);
}
static void create(fixture *f,unsigned nv) {
    memset(f,0,sizeof(*f));lie_pending_rows_options o={3,8,2,SIZE_MAX};
    assert(lie_pending_rows_create(&o,&f->core,NULL)==LIE_OK);
    allocate(f,nv,&o);fields_create_refusals(f,nv);
    unsigned before=cuda_calls;
    for(unsigned pseudo=0;pseudo<3;++pseudo)
        assert(construct(f,nv,(void *)(uintptr_t)pseudo,f->sizes.metadata_bytes,f->sizes.pinned_bytes)==LIE_INVALID && !f->cycle && cuda_calls==before);
    assert(construct(f,nv,(void *)16,f->sizes.metadata_bytes-1,f->sizes.pinned_bytes)==LIE_RESOURCE_LIMIT && !f->cycle);
    assert(cuda_calls==before);
    assert(construct(f,nv,(void *)16,f->sizes.metadata_bytes,f->sizes.pinned_bytes-1)==LIE_RESOURCE_LIMIT && !f->cycle && cuda_calls==before);
    assert(construct(f,nv,(void *)16,f->sizes.metadata_bytes,f->sizes.pinned_bytes)==LIE_OK);
    for(unsigned i=0;i<3;++i) {
        assert(lie_pending_rows_add(f->core,11u*(i+1u),NULL)==LIE_OK);
        for(unsigned li=0;li<2;++li) {
            f->conv[i][li]=memory(1,i*2u+li,3u*(2u*(nv/3u)+nv)*128u*2u);
            f->state[i][li]=memory(2,i*2u+li,(uint64_t)nv*128u*128u*4u);
        }
        f->states[i]=(lie_cuda_gdn_pending_state){11u*(i+1u),host(f->conv[i],sizeof(f->conv[i])),host(f->state[i],sizeof(f->state[i]))};
    }
}
static void begin(fixture *f,unsigned reversed) {
    lie_pending_rows_input first[]={{11,2},{22,3},{33,1}},second[]={{33,2},{11,3},{22,1}};
    assert(lie_pending_rows_begin(f->core,reversed?second:first,3,&f->ticket,NULL)==LIE_OK);
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_OK);
}
static void bind_refusals(fixture *f) {
    lie_pending_rows_input in[]={{11,2},{22,3},{33,1}};
    assert(lie_pending_rows_begin(f->core,in,3,&f->ticket,NULL)==LIE_OK);
    unsigned before=copy_calls;lie_pending_rows_status original=status(f);
    lie_cuda_span saved=f->state[1][1];f->state[1][1]=f->state[0][0];
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_INVALID);
    f->state[1][1]=saved;
    saved=f->conv[2][1];f->conv[2][1]=f->conv[0][0];
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_INVALID);
    f->conv[2][1]=saved;
    saved=f->conv[1][0];f->conv[1][0]=f->state[2][1];
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_INVALID);
    f->conv[1][0]=saved;
    if(separate_fields)for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
        saved=f->state[1][1];
        f->state[1][1].data=(char *)f->fields.buffers[i].data+f->field_sizes.bytes[i];
        assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_INVALID);
        f->state[1][1]=saved;
    }
    lie_pending_rows_ticket stale=f->ticket;stale.generation++;
    assert(lie_cuda_gdn_cycle_begin(f->cycle,stale,host(f->states,sizeof(f->states)),NULL)==LIE_INVALID);
    lie_pending_rows_status after=status(f);
    assert(original.phase==after.phase && original.generation==after.generation &&
           !after.layers_attempted && copy_calls==before && f->cycle->round.phase==LIE_GDN_CYCLE_IDLE);
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(f->states)),NULL)==LIE_OK);
}
static void forward(fixture *f,unsigned nv,lie_cuda_span guard) {
    lie_cuda_gdn_cycle_weights w=weights(nv);
    numerical_calls=0;fail_stage=UINT_MAX;
    for(unsigned li=0;li<2;++li) {
        lie_cuda_gdn_round_args a;
        w.convention=li?LIE_GDN_GGUF_TILED:LIE_GDN_TENSORFOLD;
        assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,li,&w,&a,NULL)==LIE_OK);
        assert(a.front.convention==w.convention && a.tree.convention==w.convention && a.back.convention==w.convention);
        if(separate_fields) {
            uint64_t index=(uint64_t)status(f).current_parity*2u+li;
            uint64_t stride[]={0,8u*(nv/3u)*128u*4u,8u*nv*128u*2u,8u*nv*4u,8u*nv*4u};
            for(unsigned i=0;i<5;++i)
                assert(a.front.buffers[LIE_GDN_IO_Q+i].data==(char *)f->fields.buffers[i].data+index*stride[i]);
            assert(a.front.buffers[LIE_GDN_IO_P].data==(char *)f->fields.buffers[LIE_GDN_CYCLE_PROJECTION].data+
                (uint64_t)li*8u*((2u*(nv/3u)+2u*nv)*128u+2u*nv)*2u);
            assert(a.back.buffers[LIE_GDN_IO_OUT].data==f->fields.buffers[LIE_GDN_CYCLE_OUT].data);
            assert(a.back.buffers[LIE_GDN_IO_XS].data==f->fields.buffers[LIE_GDN_CYCLE_XS].data);
            assert(a.tree.buffers[LIE_GDN_TREE_Y].data==f->fields.buffers[LIE_GDN_CYCLE_Y].data);
            if(transient_y) {
                assert(!a.back.buffers[LIE_GDN_IO_Y].data && !a.back.buffers[LIE_GDN_IO_Y].bytes);
                assert(lie_cuda_gdn_round_validate(&a,NULL)==LIE_INVALID);
                assert(lie_cuda_gdn_round_factory_validate(&a,NULL)==LIE_OK);
            }
            if(a.tree.pending_nodes)for(unsigned i=0;i<4;++i)
                assert(a.tree.buffers[LIE_GDN_TREE_PENDING_K+i].data==(char *)f->fields.buffers[LIE_GDN_CYCLE_K+i].data+
                    ((uint64_t)(1u-status(f).current_parity)*2u+li)*stride[i+1u]);
        }
        lie_cuda_gdn_round_args bad=a;bad.tree.max_rows++;
        assert(lie_cuda_gdn_cycle_enqueue(f->cycle,f->ticket,li,&bad,guard,NULL)==LIE_INVALID);
        assert(status(f).layers_attempted==li && numerical_calls==3u*li);
        assert(lie_cuda_gdn_cycle_enqueue(f->cycle,f->ticket,li,&a,guard,NULL)==LIE_OK);
        if(transient_y)assert(!live_y.data && last_y_bytes==(uint64_t)a.front.rows*nv*128u*2u &&
            !f->cycle->round.temporary_y.data && !f->cycle->round.fields.buffers[LIE_GDN_CYCLE_Y].data);
    }
    assert(numerical_calls==6);
}
static void fields_layer_refusals(fixture *f,unsigned nv) {
    if(!separate_fields)return;
    lie_cuda_gdn_cycle_weights w=weights(nv);lie_cuda_gdn_round_args a;
    assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,0,&w,&a,NULL)==LIE_OK);
    unsigned before=numerical_calls,uploads=copy_calls;
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
        void *tail=(char *)f->fields.buffers[i].data+f->field_sizes.bytes[i];
        assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,0,&w,tail,NULL)==LIE_INVALID);
        lie_cuda_gdn_cycle_weights invalid=w;invalid.norm_w.data=tail;
        assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,0,&invalid,&a,NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_cycle_enqueue(f->cycle,f->ticket,0,&a,host(tail,4),NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_cycle_seal(f->cycle,f->ticket,host(tail,4),LIE_PENDING_SUPPRESSED,NULL)==LIE_INVALID);
    }
    assert(numerical_calls==before && copy_calls==uploads && !status(f).layers_attempted);
}
static void finish(fixture *f,unsigned outcome) {
    lie_cuda_span flag=outcome==LIE_PENDING_SUPPRESSED?host(&f->guard,4):host(&f->final,4);
    assert(lie_cuda_gdn_cycle_seal(f->cycle,f->ticket,flag,outcome,NULL)==LIE_OK);
    if(separate_fields)for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
        void *tail=(char *)f->fields.buffers[i].data+f->field_sizes.bytes[i];
        assert(lie_cuda_gdn_cycle_poll(f->cycle,f->ticket,tail,NULL)==LIE_INVALID);
    }
    unsigned done=99;not_ready=1;
    assert(lie_cuda_gdn_cycle_poll(f->cycle,f->ticket,&done,NULL)==LIE_OK && !done && status(f).phase==LIE_PENDING_SEALED);
    assert(lie_cuda_gdn_cycle_poll(f->cycle,f->ticket,&done,NULL)==LIE_OK && done && status(f).phase==LIE_PENDING_READY);
}
static void destroy(fixture *f) {
    lie_error e={0};lie_status r=lie_cuda_gdn_cycle_close(&f->cycle,&e);
    if(r!=LIE_OK)fprintf(stderr,"GDN fixture close: status=%u phase=%u generation=%llu error=%s\n",
        r,f->cycle?f->cycle->round.phase:0,f->cycle?(unsigned long long)f->cycle->round.ticket.generation:0,e.message);
    assert(r==LIE_OK && !f->cycle);
    assert(lie_pending_rows_close(&f->core,NULL)==LIE_OK && !f->core);free(f->arena.data);
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)free(f->fields.buffers[i].data);
}
static void paired_rounds(void) {
    fixture f;
    create(&f,24u);
    for(unsigned round=0;round<2u;++round) {
        const unsigned selected[]={round,round+1u};
        const lie_pending_rows_input input[]={{f.states[selected[0]].id,1u},
                                             {f.states[selected[1]].id,1u}};
        const lie_cuda_gdn_pending_state state[]={f.states[selected[0]],f.states[selected[1]]};
        lie_cuda_span convolution[4],recurrent[4];
        for(unsigned layer=0;layer<2u;++layer) {
            for(unsigned slot=0;slot<2u;++slot) {
                unsigned index=layer*2u+slot,stream=selected[slot];
                unsigned alternative=round&&slot==0u?0u:1u;
                convolution[index]=memory(1u+alternative*2u,stream*2u+layer,f.conv[stream][layer].bytes);
                recurrent[index]=memory(2u+alternative*2u,stream*2u+layer,f.state[stream][layer].bytes);
            }
        }
        const lie_cuda_span conv_span=host(convolution,sizeof(convolution));
        const lie_cuda_span recurrent_span=host(recurrent,sizeof(recurrent));
        assert(lie_pending_rows_begin(f.core,input,2u,&f.ticket,NULL)==LIE_OK);
        const lie_cuda_span saved=recurrent[0];
        recurrent[0]=f.state[selected[0]][0];
        assert(lie_cuda_gdn_cycle_begin_paired(f.cycle,f.ticket,host(state,sizeof(state)),
            conv_span,recurrent_span,NULL)==LIE_INVALID);
        recurrent[0]=saved;
        assert(lie_cuda_gdn_cycle_begin_paired(f.cycle,f.ticket,host(state,sizeof(state)),
            conv_span,recurrent_span,NULL)==LIE_OK);
        lie_cuda_gdn_round_args args;
        lie_cuda_gdn_cycle_weights w=weights(24u);
        assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0u,&w,&args,NULL)==LIE_OK);
        assert(args.tree.save_final&&!args.tree.pending_nodes&&args.tree.final_loans.data==recurrent);
        forward(&f,24u,(lie_cuda_span){0});
        finish(&f,LIE_PENDING_EXECUTED);
        const int32_t partial[]={1,0},complete[]={1,1};
        lie_cuda_gdn_cycle_commit commit;
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,partial,2u,&commit,NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,complete,2u,&commit,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4u),NULL)==LIE_OK);
        uint32_t done=0;
        not_ready=1;
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK&&!done);
        assert(status(&f).phase==LIE_PENDING_COMMITTING);
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK&&done);
        assert(status(&f).pending_streams==0u&&status(&f).accepted_rounds==round+1u);
        for(unsigned layer=0;layer<2u;++layer) {
            for(unsigned slot=0;slot<2u;++slot) {
                f.conv[selected[slot]][layer]=convolution[layer*2u+slot];
                f.state[selected[slot]][layer]=recurrent[layer*2u+slot];
            }
        }
    }
    destroy(&f);
}
static void *foreign(void *arg) {
    fixture *f=arg;lie_cuda_gdn_cycle_weights w=weights(24);lie_cuda_gdn_round_args a;
    unsigned before=cuda_calls;
    assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,0,&w,&a,NULL)==LIE_WRONG_OWNER);
    assert(cuda_calls==before);return NULL;
}
static void plan_refusals(void) {
    lie_pending_rows_options o={3,8,2,SIZE_MAX};
    lie_cuda_gdn_cycle_sizes out;memset(&out,0x5a,sizeof(out));lie_cuda_gdn_cycle_sizes saved=out;
    unsigned before=cuda_calls;
    assert(lie_cuda_gdn_cycle_plan(NULL,8,24,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    assert(lie_cuda_gdn_cycle_plan(&o,8,24,NULL,NULL)==LIE_INVALID);
    assert(lie_cuda_gdn_cycle_plan(&o,8,24,(lie_cuda_gdn_cycle_sizes *)(uintptr_t)(UINTPTR_MAX-7u),NULL)==LIE_INVALID);
    assert(lie_cuda_gdn_cycle_plan(&o,8,24,(lie_cuda_gdn_cycle_sizes *)&o,NULL)==LIE_INVALID && o.max_streams==3);
    o.max_rows=INT32_MAX;
    assert(lie_cuda_gdn_cycle_plan(&o,8,24,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    assert(lie_cuda_gdn_cycle_plan(&o,8,48,&out,NULL)==LIE_INVALID && !memcmp(&out,&saved,sizeof(out)));
    lie_cuda_gdn_cycle_fields_sizes fields;memset(&fields,0x5a,sizeof(fields));
    lie_cuda_gdn_cycle_fields_sizes field_saved=fields;
    assert(lie_cuda_gdn_cycle_fields_plan(NULL,8,24,&fields,NULL)==LIE_INVALID && !memcmp(&fields,&field_saved,sizeof(fields)));
    assert(lie_cuda_gdn_cycle_fields_plan(&o,8,24,&fields,NULL)==LIE_INVALID && !memcmp(&fields,&field_saved,sizeof(fields)));
    o.max_rows=8;
    assert(lie_cuda_gdn_cycle_fields_plan(&o,8,24,(lie_cuda_gdn_cycle_fields_sizes *)&o,NULL)==LIE_INVALID && o.max_streams==3);
    assert(lie_cuda_gdn_cycle_fields_plan(&o,8,24,&fields,NULL)==LIE_OK);
    assert(fields.bytes[LIE_GDN_CYCLE_Q]==8u*8u*128u*4u && fields.bytes[LIE_GDN_CYCLE_K]==4u*8u*8u*128u*4u);
    assert(fields.bytes[LIE_GDN_CYCLE_V]==4u*8u*24u*128u*2u && fields.bytes[LIE_GDN_CYCLE_G]==4u*8u*24u*4u);
    assert(fields.bytes[LIE_GDN_CYCLE_BETA]==fields.bytes[LIE_GDN_CYCLE_G]);
    assert(fields.bytes[LIE_GDN_CYCLE_XS]==8u*24u*16u && fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS]==12u);
    assert(cuda_calls==before);
}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && (!strcmp(argv[1],"--fields") || !strcmp(argv[1],"--factory"))));
    separate_fields=argc==2;transient_y=argc==2 && !strcmp(argv[1],"--factory");
    plan_refusals();
    if(!separate_fields)paired_rounds();
    for(unsigned nv=24;nv<=48;nv+=24) {
        fixture f;create(&f,nv);bind_refusals(&f);
        fields_layer_refusals(&f,nv);
        pthread_t thread;assert(!pthread_create(&thread,NULL,foreign,&f));assert(!pthread_join(thread,NULL));
        assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_INVALID && f.cycle);
        lie_cuda_gdn_cycle_weights first=weights(nv);lie_cuda_gdn_round_args untouched;
        memset(&untouched,0x5a,sizeof(untouched));lie_cuda_gdn_round_args saved=untouched;
        first.conv_w=f.conv[0][0];
        assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&first,&untouched,NULL)==LIE_INVALID && !memcmp(&saved,&untouched,sizeof(saved)));
        current_device=1;
        assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&first,&untouched,NULL)==LIE_WRONG_OWNER && !memcmp(&saved,&untouched,sizeof(saved)));
        current_device=0;
        forward(&f,nv,(lie_cuda_span){0});finish(&f,LIE_PENDING_EXECUTED);
        int32_t kept[]={1,2,0};lie_cuda_gdn_cycle_commit commit;
        if(separate_fields)for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
            if(transient_y && i==LIE_GDN_CYCLE_Y)continue;
            void *tail=(char *)f.fields.buffers[i].data+f.field_sizes.bytes[i];
            assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,tail,3,&commit,NULL)==LIE_INVALID);
            assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,kept,3,tail,NULL)==LIE_INVALID);
            assert(status(&f).phase==LIE_PENDING_READY && !status(&f).accepted_rounds);
        }
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,kept,3,&commit,NULL)==LIE_OK);
        if(separate_fields)assert(commit.projection.data==f.fields.buffers[LIE_GDN_CYCLE_PROJECTION].data &&
            commit.projection.bytes==f.field_sizes.bytes[LIE_GDN_CYCLE_PROJECTION]);
        assert(status(&f).phase==LIE_PENDING_COMMITTING && !status(&f).current_parity);
        assert(lie_pending_rows_cancel(f.core,f.ticket,NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_cycle_discard(f.cycle,f.ticket,NULL)==LIE_INVALID);
        assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_INVALID && f.cycle);
        memset(kept,0,sizeof(kept));assert(((const int32_t *)commit.counts.data)[0]==1 && ((const int32_t *)commit.counts.data)[1]==2);
        assert(commit.layers==2 && commit.streams==3 && commit.rows==6 && commit.max_rows==8);
        unsigned windows_before=window_calls,copies_before=copy_calls;
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(window_calls==windows_before+1 && copy_calls==copies_before+1);
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_INVALID);
        assert(window_calls==windows_before+1 && copy_calls==copies_before+1);
        assert(status(&f).phase==LIE_PENDING_COMMITTING && !status(&f).current_parity);
        assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),NULL)==LIE_OK);
        uint64_t queued=0;
        assert(lie_pending_rows_queued_generation(f.core,&queued,NULL)==LIE_OK && queued==f.ticket.generation);
        assert(status(&f).phase==LIE_PENDING_IDLE && status(&f).current_parity==1 && status(&f).pending_streams==2);
        unsigned done=99;not_ready=1;
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK && !done && status(&f).current_parity==1);
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK && done && status(&f).current_parity==1 && status(&f).pending_streams==2);
        assert(lie_pending_rows_queued_generation(f.core,&queued,NULL)==LIE_OK && !queued);
        begin(&f,1);lie_cuda_gdn_cycle_weights w=weights(nv);lie_cuda_gdn_round_args a;
        assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&w,&a,NULL)==LIE_OK);
        assert(a.tree.pending_nodes==6 && a.tree.pending_width==2 && a.tree.buffers[LIE_GDN_TREE_PENDING_K].data!=a.tree.buffers[LIE_GDN_TREE_K].data);
        f.guard=1;forward(&f,nv,host(&f.guard,4));finish(&f,LIE_PENDING_SUPPRESSED);
        assert(lie_cuda_gdn_cycle_discard(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(status(&f).current_parity==1 && status(&f).pending_streams==2);
        begin(&f,1);forward(&f,nv,(lie_cuda_span){0});finish(&f,LIE_PENDING_EXECUTED);
        assert(lie_pending_rows_cancel(f.core,f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_discard(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(!status(&f).pending_streams && status(&f).current_parity==1);
        begin(&f,0);forward(&f,nv,(lie_cuda_span){0});finish(&f,LIE_PENDING_EXECUTED);
        int32_t zero[]={0,0,0};
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,zero,3,&commit,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK && done);
        assert(!status(&f).pending_streams && !status(&f).current_parity && status(&f).accepted_rounds==2);
        /* Closing an idle cycle after a new core begin must preserve resources
         * on refusal, so the cycle can still bind/use that admitted cohort. */
        lie_pending_rows_input last[]={{11,1},{22,1},{33,1}};
        assert(lie_pending_rows_begin(f.core,last,3,&f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_INVALID && f.cycle);
        assert(lie_cuda_gdn_cycle_begin(f.cycle,f.ticket,host(f.states,sizeof(f.states)),NULL)==LIE_OK);
        assert(lie_pending_rows_cancel(f.core,f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_seal(f.cycle,f.ticket,(lie_cuda_span){0},LIE_PENDING_SUPPRESSED,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK && done);
        assert(lie_cuda_gdn_cycle_discard(f.cycle,f.ticket,NULL)==LIE_OK);destroy(&f);
    }
    for(unsigned stage=0;stage<3;++stage) {
        fixture f;create(&f,24);begin(&f,0);lie_cuda_gdn_cycle_weights w=weights(24);lie_cuda_gdn_round_args a;
        assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&w,&a,NULL)==LIE_OK);
        numerical_calls=0;fail_stage=stage;
        assert(lie_cuda_gdn_cycle_enqueue(f.cycle,f.ticket,0,&a,(lie_cuda_span){0},NULL)==LIE_BACKEND_FAILED);
        assert(numerical_calls==stage+1 && status(&f).cancelled && status(&f).phase==LIE_PENDING_ACTIVE);
        fail_drain=1;assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_BACKEND_FAILED && f.cycle && status(&f).phase==LIE_PENDING_ACTIVE);
        fail_drain=0;fail_free=1;assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_BACKEND_FAILED && f.cycle && status(&f).phase==LIE_PENDING_FAILED);
        fail_free=0;destroy(&f);fail_stage=UINT_MAX;
    }
    fixture f;create(&f,24);begin(&f,0);forward(&f,24,(lie_cuda_span){0});finish(&f,LIE_PENDING_EXECUTED);
    int32_t kept[]={1,2,1};lie_cuda_gdn_cycle_commit commit;
    assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,kept,3,&commit,NULL)==LIE_OK);
    fail_event=1;assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),NULL)==LIE_BACKEND_FAILED);
    assert(status(&f).phase==LIE_PENDING_COMMITTING && !status(&f).current_parity);
    fail_event=0;destroy(&f);
    /* Frozen convolution counts may submit once only. An upload or numerical
     * failure retains COMMITTING metadata until an actual successful drain. */
    for(unsigned failure=0;failure<2;++failure) {
        fixture commit_failed;create(&commit_failed,24);begin(&commit_failed,0);
        forward(&commit_failed,24,(lie_cuda_span){0});finish(&commit_failed,LIE_PENDING_EXECUTED);
        assert(lie_cuda_gdn_cycle_accept_begin(commit_failed.cycle,commit_failed.ticket,kept,3,&commit,NULL)==LIE_OK);
        unsigned before_window=window_calls;
        if(!failure)fail_copy=copy_calls;
        else fail_window=1;
        assert(lie_cuda_gdn_cycle_accept_convolution(commit_failed.cycle,commit_failed.ticket,NULL)==LIE_BACKEND_FAILED);
        assert(window_calls==before_window+failure && status(&commit_failed).phase==LIE_PENDING_COMMITTING);
        assert(!status(&commit_failed).current_parity && !status(&commit_failed).accepted_rounds);
        assert(lie_cuda_gdn_cycle_accept_convolution(commit_failed.cycle,commit_failed.ticket,NULL)==LIE_BACKEND_FAILED);
        fail_copy=UINT_MAX;fail_window=0;fail_drain=1;
        assert(lie_cuda_gdn_cycle_close(&commit_failed.cycle,NULL)==LIE_BACKEND_FAILED && commit_failed.cycle);
        assert(status(&commit_failed).phase==LIE_PENDING_COMMITTING && !status(&commit_failed).current_parity);
        fail_drain=0;destroy(&commit_failed);
    }
    /* Partial creation is a retained, explicitly poisoned handle. */
    for(unsigned failure=0;failure<2;++failure) {
        fixture partial={0};lie_pending_rows_options o={3,8,2,SIZE_MAX};
        assert(lie_pending_rows_create(&o,&partial.core,NULL)==LIE_OK);
        allocate(&partial,24,&o);fail_event_create=!failure;fail_host=failure;
        assert(construct(&partial,24,(void *)16,partial.sizes.metadata_bytes,partial.sizes.pinned_bytes)==LIE_BACKEND_FAILED && partial.cycle && status(&partial).holds==1);
        fail_event_create=fail_host=0;destroy(&partial);
    }
    /* Every table upload can fail after admission without releasing queued
     * descriptors. Close needs a real successful (simulated here) stream drain. */
    for(unsigned upload=0;upload<2;++upload) {
        fixture failed;create(&failed,24);lie_pending_rows_input in[]={{11,2},{22,3},{33,1}};
        assert(lie_pending_rows_begin(failed.core,in,3,&failed.ticket,NULL)==LIE_OK);
        copy_calls=0;fail_copy=upload;
        assert(lie_cuda_gdn_cycle_begin(failed.cycle,failed.ticket,host(failed.states,sizeof(failed.states)),NULL)==LIE_BACKEND_FAILED);
        assert(status(&failed).phase==LIE_PENDING_ACTIVE && status(&failed).cancelled && !status(&failed).layers_attempted);
        fail_copy=UINT_MAX;destroy(&failed);
    }
    for(unsigned failure=0;failure<4;++failure) {
        fixture failed;create(&failed,24);begin(&failed,0);forward(&failed,24,(lie_cuda_span){0});
        if(failure<3) {
            if(failure==0)failed.final=1;
            if(failure==1)failed.guard=0;
            /* A zero immutable guard never proves suppression. */
            if(failure==1) {
                assert(lie_cuda_gdn_cycle_seal(failed.cycle,failed.ticket,host(&failed.guard,4),LIE_PENDING_SUPPRESSED,NULL)==LIE_INVALID);
                assert(lie_cuda_gdn_cycle_seal(failed.cycle,failed.ticket,host(&failed.final,4),LIE_PENDING_UNCERTAIN,NULL)==LIE_OK);
            } else assert(lie_cuda_gdn_cycle_seal(failed.cycle,failed.ticket,host(&failed.final,4),LIE_PENDING_EXECUTED,NULL)==LIE_OK);
            unsigned done=99;fail_query=failure==2;
            assert(lie_cuda_gdn_cycle_poll(failed.cycle,failed.ticket,&done,NULL)==LIE_BACKEND_FAILED);
            assert(done==(failure==2?99u:1u) && !status(&failed).current_parity && !status(&failed).accepted_rounds);
            fail_query=0;
        } else {
            finish(&failed,LIE_PENDING_EXECUTED);
            int32_t accepted[]={1,2,1};
            assert(lie_cuda_gdn_cycle_accept_begin(failed.cycle,failed.ticket,accepted,3,&commit,NULL)==LIE_OK);
            failed.final=1;
            assert(lie_cuda_gdn_cycle_accept_seal(failed.cycle,failed.ticket,host(&failed.final,4),NULL)==LIE_OK);
            unsigned done=99;
            assert(lie_cuda_gdn_cycle_accept_poll(failed.cycle,failed.ticket,&done,NULL)==LIE_BACKEND_FAILED && done==1);
            /* Queued acceptance publishes replay parity before its GPU fault
             * is observed; the failed core poisons any dependent successor. */
            assert(status(&failed).phase==LIE_PENDING_FAILED && status(&failed).current_parity==1 && status(&failed).accepted_rounds==1);
        }
        fail_event_destroy=1;
        assert(lie_cuda_gdn_cycle_close(&failed.cycle,NULL)==LIE_BACKEND_FAILED && failed.cycle && status(&failed).holds==1);
        fail_event_destroy=0;destroy(&failed);
    }
    /* An all-layer shared guard that turns out zero poisons a falsely claimed
     * suppression after the event, preserving the preceding frontier. */
    fixture guarded;create(&guarded,24);begin(&guarded,0);
    forward(&guarded,24,host(&guarded.guard,4));
    assert(lie_cuda_gdn_cycle_seal(guarded.cycle,guarded.ticket,host(&guarded.guard,4),LIE_PENDING_SUPPRESSED,NULL)==LIE_OK);
    unsigned done=99;
    assert(lie_cuda_gdn_cycle_poll(guarded.cycle,guarded.ticket,&done,NULL)==LIE_BACKEND_FAILED && done==1);
    destroy(&guarded);
    if(transient_y) {
        for(unsigned bad=1;bad<=7;++bad) {
            fixture f;create(&f,24);begin(&f,0);lie_cuda_gdn_cycle_weights w=weights(24);lie_cuda_gdn_round_args a;
            assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&w,&a,NULL)==LIE_OK);
            numerical_calls=0;bad_y=bad;unsigned retired_before=factory_retires;
            assert(lie_cuda_gdn_cycle_enqueue(f.cycle,f.ticket,0,&a,host(&f.guard,4),NULL)==LIE_BACKEND_FAILED);
            assert(numerical_calls==1 && f.cycle->round.phase==LIE_GDN_CYCLE_FAILED && status(&f).cancelled);
            assert(factory_retires==retired_before);
            fail_drain=1;assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_BACKEND_FAILED && f.cycle);
            assert(factory_retires==retired_before);
            fail_drain=bad_y=0;destroy(&f);assert(!live_y.data && factory_retires==retired_before+(bad!=1));
        }
        for(unsigned failure=0;failure<3;++failure) {
            fixture f;create(&f,24);begin(&f,0);lie_cuda_gdn_cycle_weights w=weights(24);lie_cuda_gdn_round_args a;
            assert(lie_cuda_gdn_cycle_layer(f.cycle,f.ticket,0,&w,&a,NULL)==LIE_OK);
            numerical_calls=0;fail_acquire=failure<2;partial_acquire=failure==1;fail_retire=failure==2;
            unsigned acquire_before=factory_acquires,retire_before=factory_retires;
            assert(lie_cuda_gdn_cycle_enqueue(f.cycle,f.ticket,0,&a,(lie_cuda_span){0},NULL)==
                (failure<2?LIE_RESOURCE_LIMIT:LIE_BACKEND_FAILED));
            assert(numerical_calls==(failure<2?1u:3u) && factory_acquires==acquire_before+1u);
            assert(factory_retires==retire_before+(failure==2) && f.cycle->round.phase==LIE_GDN_CYCLE_FAILED && status(&f).cancelled);
            assert((live_y.data!=NULL)==(failure!=0));
            fail_drain=1;assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_BACKEND_FAILED && f.cycle);
            assert(factory_retires==retire_before+(failure==2));
            fail_drain=0;
            if(failure==2) {
                assert(lie_cuda_gdn_cycle_close(&f.cycle,NULL)==LIE_BACKEND_FAILED && f.cycle && live_y.data);
                assert(status(&f).holds==1 && status(&f).phase==LIE_PENDING_FAILED);
            }
            fail_acquire=partial_acquire=fail_retire=0;destroy(&f);assert(!live_y.data);
        }
        assert(factory_acquires && factory_retires);
    }
    printf("HOST GDN cycle simulator (%s): retained banks/tables, C17 submission order, two event frontiers, irrevocable prefix counts and failed-drain retirement; no GPU/model inference\n",
        transient_y?"original exact-row Y factory":separate_fields?"separate complete field loans":"legacy arena");
    return 0;
}
