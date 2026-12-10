/* SPDX-License-Identifier: MIT */
/* Real bundle planning/retirement, synthetic HOST allocation; no model forward. */
#include <cuda_runtime_api.h>
cudaError_t cudaMemsetAsync(void *,int,size_t,cudaStream_t);
#include "../src/cuda_qwen4exp_weights.c"
#include <assert.h>
static unsigned dense_close_fail,dense_close_calls;
static lie_qwen4exp_config config;
static lie_qwen4exp_layer layer;
static const lie_qwen4exp_global global={.ple_table={.index=9u}};
static lie_gguf_tensor_info tensors[10];
static unsigned allocations,uploads,retirements,live,fail_allocate,fail_upload,fail_retire;
static uint64_t allocation_bytes=UINT64_C(16480)*80*34;
static uint64_t fp8_allocation_bytes;
static uint64_t packed_allocation_bytes;
static unsigned packed_reads;
static unsigned fp8_stage_calls;
static unsigned q8_joint_pack_calls;
static unsigned bf16_probe,host_copies;
static unsigned char bf16_source[32];
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
static unsigned native_probe,native_inexact;
lie_status lie_gguf_file_check(const lie_gguf_file *file,lie_error *e) {
    (void)e;assert(file&&native_probe);return LIE_OK;
}
size_t lie_gguf_tensor_count(const lie_gguf_file *file) {
    assert(file);return sizeof(tensors)/sizeof(*tensors);
}
static unsigned native_drains;
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,cudaStream_t stream) {
    assert(native_probe&&stream==(void *)(uintptr_t)0x70000000u);
    return cudaMemcpy(dst,src,bytes,kind);
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(native_probe&&stream==(void *)(uintptr_t)0x70000000u);
    ++native_drains;return cudaSuccess;
}
#endif
void *lie_cuda_weight_source_stream(const lie_cuda_weight_source *s) {
    assert(s);return (void *)(uintptr_t)0x70000000u;
}
lie_status lie_cuda_q8_0_pack_enqueue(lie_cuda_span raw,uint32_t n,uint32_t k,
    lie_cuda_span codes,lie_cuda_span scales,void *stream,lie_error *e) {
    (void)e;assert(raw.data&&codes.data&&scales.data&&stream&&k==2560u);
    lie_cuda_q8_0_pack_sizes z;
    assert(lie_cuda_q8_0_pack_plan(n,k,&z,NULL)==LIE_OK);
    assert(raw.bytes==(uint64_t)n*80u*34u&&
        codes.bytes==z.code_bytes&&scales.bytes==z.scale_bytes);
    ++q8_joint_pack_calls;return LIE_OK;
}
lie_status lie_cuda_q8_0_stage_fp8_plan(const lie_cuda_q8_0_stage_fp8_args *a,
    lie_cuda_q8_0_stage_fp8_sizes *z,lie_error *e) {
    (void)e;
    if(!a||!z||!a->n||a->npad!=((a->n+127u)&~127u)||a->k!=64u)return LIE_INVALID;
    *z=(lie_cuda_q8_0_stage_fp8_sizes){(uint64_t)a->n*2u*34u,(uint64_t)a->npad*64u,(uint64_t)a->npad*2u};
    return LIE_OK;
}
lie_status lie_cuda_q8_0_stage_fp8_enqueue(const lie_cuda_q8_0_stage_fp8_args *a,
    lie_error *e) {
    (void)e;assert(a&&a->stream&&a->fp8.data&&a->group_scale.data);
    ++fp8_stage_calls;return LIE_OK;
}
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {assert(m);return &config;}
const lie_qwen4exp_global *lie_qwen4exp_gguf_global(const lie_qwen4exp_gguf *m) {assert(m);return &global;}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {assert(m);return i?NULL:&layer;}
const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *m) {assert(m);return (const lie_gguf_file *)(uintptr_t)0x1000;}
const lie_gguf_tensor_info *lie_gguf_file_tensor_at(const lie_gguf_file *f,size_t i) {assert(f);return i<10?tensors+i:NULL;}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t n,void **out,lie_error *e) {
    (void)e;assert(m&&(n==allocation_bytes||n==fp8_allocation_bytes||n==2u*fp8_allocation_bytes||n==packed_allocation_bytes)&&out&&!*out);++allocations;
    if(fail_allocate)return LIE_RESOURCE_LIMIT;
    *out=aligned_alloc(16,(size_t)n);assert(*out);++live;return LIE_OK;
}
lie_status lie_cuda_weight_source_upload(lie_cuda_weight_source *s,const char *name,
    lie_cuda_span destination,lie_error *e) {
    (void)e;assert(s&&name&&destination.data&&destination.bytes);++uploads;
    return uploads==fail_upload?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e) {
    (void)e;assert(m&&live>=1&&b.data&&(b.bytes==allocation_bytes||b.bytes==fp8_allocation_bytes||b.bytes==2u*fp8_allocation_bytes||b.bytes==packed_allocation_bytes));++retirements;
    if(fail_retire){fail_retire=0;return LIE_BACKEND_FAILED;}
    free(b.data);--live;return LIE_OK;
}
lie_status lie_cuda_weight_tensor_retire(lie_cuda_weight_tensor **p,lie_error *e) {(void)p;(void)e;assert(0);return LIE_INVALID;}
lie_status lie_cuda_weight_source_close(lie_cuda_weight_source **s,lie_error *e) {(void)e;assert(!live&&s&&*s);*s=NULL;return LIE_OK;}
lie_status lie_gguf_tensor_read(const lie_gguf_file *file,size_t tensor,
    uint64_t offset,void *out,size_t bytes,lie_error *e) {
    (void)e;assert(file&&offset==0u&&out);
#if LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    if(native_probe) {
        assert((tensor==5u||tensor==6u||tensor==8u)&&bytes==tensors[tensor].data_bytes);
        unsigned char *data=out;
        memset(data,0,bytes);
        for(size_t i=3;i<bytes;i+=4u)data[i]=0x3fu;
        if(native_inexact&&tensor==6u)data[bytes-4u]=1u;
        return LIE_OK;
    }
#endif
    assert(tensor<3u);
    if(bf16_probe) {
        assert(tensor==0u&&bytes==sizeof(bf16_source));
        memcpy(out,bf16_source,bytes);return LIE_OK;
    }
    ++packed_reads;
    for(size_t i=0;i<bytes;++i)((unsigned char *)out)[i]=(unsigned char)(i*37u+tensor*19u);
    return LIE_OK;
}
cudaError_t cudaMemcpy(void *dst,const void *src,size_t bytes,int kind) {
    assert(dst&&src&&kind==cudaMemcpyHostToDevice);++host_copies;memcpy(dst,src,bytes);return cudaSuccess;
}
const char *cudaGetErrorString(cudaError_t code) {(void)code;return "CUDA mock failure";}
static void catalogue(void) {
    config=(lie_qwen4exp_config){.trunk_layers=1};layer=(lie_qwen4exp_layer){.kind=LIE_QWEN4EXP_RECURRENT};
    const uint32_t fields[]={0,1,5,6},columns[]={10240,6144,48,48};
    const char *names[]={"qkv","z","b","a"};
    for(unsigned i=0;i<4;++i) {
        unsigned f=fields[i];tensors[f]=(lie_gguf_tensor_info){.name=names[i],
            .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={2560,columns[i]},
            .data_bytes=(uint64_t)columns[i]*80*34};
        layer.recurrent[f]=(lie_qwen4exp_tensor){.index=f,.info=tensors+f};
    }
}
static lie_cuda_qwen4exp_weights *make_owner(void) {
    lie_cuda_qwen4exp_weights *w=calloc(1,sizeof(*w));assert(w);
    w->owner=pthread_self();w->model=(const lie_qwen4exp_gguf *)(uintptr_t)0x2000;
    w->memory=(lie_cuda_memory *)(uintptr_t)0x3000;w->source=(lie_cuda_weight_source *)(uintptr_t)0x4000;
    w->tensor_count=10;w->resident_count=layer.kind==LIE_QWEN4EXP_RECURRENT?4u:5u;w->spans=calloc(10,sizeof(*w->spans));w->fp8_prefill=calloc(10,sizeof(*w->fp8_prefill));
    w->order=malloc(w->resident_count*sizeof(*w->order));assert(w->spans&&w->fp8_prefill&&w->order);
    const uint32_t fields[]={0,1,5,6},qsa_fields[]={0,1,2,6,7};
    memcpy(w->order,layer.kind==LIE_QWEN4EXP_RECURRENT?fields:qsa_fields,w->resident_count*sizeof(*w->order));
    assert(collect_projection_bundles(w->model,10,w->projection_bundles,&w->projection_bundle_count,NULL)==LIE_OK);
    assert(w->projection_bundle_count==1);return w;
}

static void exact_bf16_preparation(void) {
    assert(!live);bf16_probe=1u;allocation_bytes=16u;
    tensors[0]=(lie_gguf_tensor_info){.name="conv",.name_bytes=4u,
        .type=LIE_GGUF_F32,.rank=1u,.dimensions={8u},.data_bytes=32u};
    bf16_view_entry entry={.tensor_index=0u,.rank=1u,.elements=8u,.bytes=16u};
    lie_cuda_qwen4exp_weights w={.model=(void *)(uintptr_t)0x2000,
        .memory=(void *)(uintptr_t)0x3000,.bf16_count=1u,.bf16_views=&entry,
        .bf16_bytes=16u};
    const uint16_t values[]={0x3f80,0x8000,0x0001,0x7f7f,0xbf80,0x0080,0x0000,0x3fc0};
    for(size_t i=0;i<8u;++i) {
        bf16_source[i*4u]=bf16_source[i*4u+1u]=0u;
        bf16_source[i*4u+2u]=(unsigned char)values[i];
        bf16_source[i*4u+3u]=(unsigned char)(values[i]>>8);
    }
    const unsigned allocated_before=allocations,copied_before=host_copies;
    bf16_source[28]=1u; /* Only the last parameter would lose information. */
    lie_error error={{0}};
    assert(prepare_bf16_views(&w,&error)==LIE_UNSUPPORTED);
    assert(strstr(error.message,"conv")&&strstr(error.message,"Lossy model weight conversion"));
    assert(!w.bf16_ready&&!w.bf16_arena.data&&!w.loaded_bytes&&!live);
    assert(allocations==allocated_before&&host_copies==copied_before);
    bf16_source[28]=0u;
    assert(prepare_bf16_views(&w,&error)==LIE_OK);
    assert(w.bf16_ready&&w.bf16_arena.bytes==16u&&w.loaded_bytes==16u&&live==1u);
    assert(allocations==allocated_before+1u&&host_copies==copied_before+1u);
    assert(!memcmp(w.bf16_arena.data,values,sizeof(values)));
    assert(lie_cuda_memory_retire(w.memory,(lie_cache_buffer){w.bf16_arena.data,16u},NULL)==LIE_OK);
    assert(!live);bf16_probe=0u;
}

int main(void) {
    lie_cuda_qwen4exp_weights *handle_owner=calloc(1,sizeof(*handle_owner));assert(handle_owner);
    handle_owner->source=(lie_cuda_weight_source *)(uintptr_t)0x4000;
    handle_owner->owner=pthread_self();handle_owner->dense_prefill_handle=(void *)(uintptr_t)1;
    dense_close_fail=1;
    assert(lie_cuda_qwen4exp_weights_close(&handle_owner,NULL)==LIE_BACKEND_FAILED);
    assert(handle_owner&&handle_owner->dense_prefill_handle&&dense_close_calls==1);
    dense_close_fail=0;
    assert(lie_cuda_qwen4exp_weights_close(&handle_owner,NULL)==LIE_OK&&!handle_owner&&dense_close_calls==2);

    catalogue();lie_cuda_qwen4exp_weights *w=make_owner();projection_bundle *b=w->projection_bundles;
    assert(b->bytes==UINT64_C(16480)*80*34&&b->offsets[0]==0);
    for(unsigned i=0;i<4;++i) {
        uint32_t index=w->order[i];assert(find_projection_bundle(w,index)==b);
        assert(upload_projection_bundle_tensor(w,b,index,tensors+index,NULL)==LIE_OK);
        assert(allocations==1&&live==1&&uploads==i+1);
        assert(w->spans[index].bytes==tensors[index].data_bytes);
        assert((uintptr_t)w->spans[index].data==(uintptr_t)b->storage.data+b->offsets[i]);
    }
    assert(!find_projection_bundle(w,2));
    void *parent=b->storage.data;fail_retire=1;
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&live==1);
    assert(w->projection_bundles[0].storage.data==parent&&w->spans[0].data==parent);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live&&retirements==2);
    allocations=uploads=retirements=0;fail_upload=2;w=make_owner();b=w->projection_bundles;
    assert(upload_projection_bundle_tensor(w,b,0,tensors,NULL)==LIE_OK);
    assert(upload_projection_bundle_tensor(w,b,1,tensors+1,NULL)==LIE_BACKEND_FAILED);
    assert(live==1&&allocations==1&&uploads==2);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live&&retirements==1);
    fail_upload=0;fail_allocate=1;w=make_owner();
    assert(upload_projection_bundle_tensor(w,w->projection_bundles,0,tensors,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);
    fail_allocate=0;catalogue();
    tensors[5].type=tensors[6].type=LIE_GGUF_F32;
    tensors[5].data_bytes=tensors[6].data_bytes=UINT64_C(2560)*48*4;
    allocation_bytes=UINT64_C(16384)*80*34+2*tensors[5].data_bytes;
    w=make_owner();b=w->projection_bundles;assert(b->bytes==allocation_bytes);
    for(unsigned i=0;i<4;++i) {
        uint32_t index=w->order[i];
        assert(upload_projection_bundle_tensor(w,b,index,tensors+index,NULL)==LIE_OK);
        assert(w->spans[index].bytes==tensors[index].data_bytes);
        assert((uintptr_t)w->spans[index].data==(uintptr_t)b->storage.data+b->offsets[i]);
    }
    uint32_t prefix_columns=0u;uint64_t prefix_bytes=0u;
    assert(projection_q8_prefix(lie_qwen4exp_gguf_file(w->model),b,
        &prefix_columns,&prefix_bytes,NULL)==LIE_OK);
    assert(prefix_columns==16384u&&prefix_bytes==UINT64_C(16384)*80u*34u);
    lie_cuda_q8_0_pack_sizes joint_layout;
    assert(lie_cuda_q8_0_pack_plan(prefix_columns,2560u,&joint_layout,NULL)==LIE_OK);
    packed_allocation_bytes=joint_layout.code_bytes+joint_layout.scale_bytes;
    w->packed_joint_decode=1u;w->packed_joint_reserved_bytes=packed_allocation_bytes;
    w->loaded=1u;q8_joint_pack_calls=0u;
    assert(prepare_packed_joint(w,NULL)==LIE_OK&&q8_joint_pack_calls==1u&&live==2u);
    lie_cuda_qwen4exp_tensor_view first;
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.recurrent[0],&first,NULL)==LIE_OK);
    assert(first.packed_joint_q8_columns==prefix_columns&&
        first.packed_joint_q8_codes.bytes==joint_layout.code_bytes&&
        first.packed_joint_q8_scales.bytes==joint_layout.scale_bytes);
    void *joint_parent=b->packed_joint.data;fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&
        b->packed_joint.data==joint_parent&&live==2u);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);
    catalogue();
    projection_bundle bundles[LIE_QWEN4EXP_Q2_LAYERS];uint32_t n=99;
    tensors[1].type=LIE_GGUF_F16;
    assert(collect_projection_bundles((void *)(uintptr_t)0x2000,9,bundles,&n,NULL)==LIE_OK&&n==0);
    catalogue();layer.recurrent[6].index=5;
    assert(collect_projection_bundles((void *)(uintptr_t)0x2000,9,bundles,&n,NULL)==LIE_INVALID);
    catalogue();--tensors[5].data_bytes;
    assert(collect_projection_bundles((void *)(uintptr_t)0x2000,9,bundles,&n,NULL)==LIE_INVALID);
    config=(lie_qwen4exp_config){.trunk_layers=1};
    layer=(lie_qwen4exp_layer){.kind=LIE_QWEN4EXP_QSA_ATTENTION};
    const uint32_t fields[]={0,1,2,6,7},columns[]={12288,512,512,512,128};
    const char *names[]={"q","k","v","iq","ik"};
    allocation_bytes=UINT64_C(13952)*80*34;allocations=uploads=retirements=0;
    for(unsigned i=0;i<5;++i) {
        unsigned f=fields[i];tensors[f]=(lie_gguf_tensor_info){.name=names[i],
            .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={2560,columns[i]},
            .data_bytes=(uint64_t)columns[i]*80*34};
        layer.attention[f]=(lie_qwen4exp_tensor){.index=f,.info=tensors+f};
    }
    w=make_owner();b=w->projection_bundles;
    assert(b->count==5&&b->bytes==allocation_bytes);
    assert(projection_q8_prefix(lie_qwen4exp_gguf_file(w->model),b,
        &prefix_columns,&prefix_bytes,NULL)==LIE_OK);
    assert(prefix_columns==13952u&&prefix_bytes==allocation_bytes);
    for(unsigned i=0;i<5;++i) {
        uint32_t index=w->order[i];assert(find_projection_bundle(w,index)==b);
        assert(upload_projection_bundle_tensor(w,b,index,tensors+index,NULL)==LIE_OK);
        assert(allocations==1&&uploads==i+1&&live==1);
        assert(w->spans[index].bytes==tensors[index].data_bytes);
        assert((uintptr_t)w->spans[index].data==(uintptr_t)b->storage.data+b->offsets[i]);
    }
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live&&retirements==1);
    tensors[7].type=LIE_GGUF_F32;
    assert(collect_projection_bundles((void *)(uintptr_t)0x2000,10,bundles,&n,NULL)==LIE_OK&&!n);
    tensors[7].type=LIE_GGUF_Q8_0;layer.attention[7].index=6;
    assert(collect_projection_bundles((void *)(uintptr_t)0x2000,10,bundles,&n,NULL)==LIE_INVALID);
    catalogue();allocations=retirements=live=fp8_stage_calls=0u;fail_retire=0u;
    fp8_allocation_bytes=128u*64u+128u*2u;
    tensors[2]=(lie_gguf_tensor_info){.name="candidate",.type=LIE_GGUF_Q8_0,
        .rank=2,.dimensions={64u,128u},.data_bytes=128u*2u*34u};
    w=make_owner();w->loaded=1u;w->resident_bytes=tensors[2].data_bytes;
    w->resident_budget_bytes=w->resident_bytes+fp8_allocation_bytes;
    w->fp8_prefill_budget_bytes=fp8_allocation_bytes;
    w->spans[2]=(lie_cuda_span){(void *)(uintptr_t)0x50000000u,tensors[2].data_bytes};
    lie_qwen4exp_tensor candidate={.index=2u,.info=tensors+2};
    lie_cuda_qwen4exp_fp8_prefill_view fp8={0};void *stream=(void *)(uintptr_t)0x60000000u;
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,&fp8,NULL)==LIE_OK);
    assert(fp8.n==128u&&fp8.npad==128u&&fp8.k==64u&&fp8.fp8_weights.bytes==8192u&&fp8.group_scales.bytes==256u);
    assert(fp8_stage_calls==1u&&allocations==1u&&live==1u);
    lie_cuda_qwen4exp_fp8_prefill_view reused={0};
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,&reused,NULL)==LIE_OK);
    assert(reused.fp8_weights.data==fp8.fp8_weights.data&&fp8_stage_calls==1u&&allocations==1u);
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,
        (void *)(uintptr_t)0x70000000u,&reused,NULL)==LIE_INVALID);
    lie_qwen4exp_dispatch_profile profile;
    assert(lie_cuda_qwen4exp_weights_profile_snapshot(w,&profile,NULL)==LIE_OK);
    assert(profile.fp8_stages==1u&&profile.fp8_hits==1u&&!profile.fp8_budget_denials);
    assert(lie_cuda_qwen4exp_weights_profile_capture(w,1u,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_weights_profile_reset(w,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_weights_profile_capture(w,0u,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_weights_profile_reset(w,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_weights_profile_snapshot(w,&profile,NULL)==LIE_OK);
    assert(!profile.fp8_stages&&!profile.fp8_hits);
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,&reused,NULL)==LIE_OK);
    assert(reused.fp8_weights.data==fp8.fp8_weights.data&&fp8_stage_calls==1u);
    lie_cuda_qwen4exp_weights_state state;
    assert(lie_cuda_qwen4exp_weights_snapshot(w,&state,NULL)==LIE_OK);
    assert(state.fp8_prefill_budget_bytes==fp8_allocation_bytes&&state.fp8_prefill_bytes==fp8_allocation_bytes);
    void *sidecar=fp8.fp8_weights.data;fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&live==1u);
    assert(w->fp8_prefill[2].allocation.data==sidecar);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live&&retirements==2u);
    w=make_owner();w->loaded=1u;w->resident_bytes=tensors[2].data_bytes;
    w->resident_budget_bytes=w->resident_bytes+1024u;
    w->fp8_prefill_budget_bytes=1024u;
    w->spans[2]=(lie_cuda_span){(void *)(uintptr_t)0x50000000u,tensors[2].data_bytes};
    const unsigned staged_before=fp8_stage_calls,allocations_before=allocations;
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,
        &fp8,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,
        &fp8,NULL)==LIE_RESOURCE_LIMIT);
    assert(fp8_stage_calls==staged_before&&allocations==allocations_before&&
        w->fp8_prefill[2].denied==1u);
    assert(lie_cuda_qwen4exp_weights_profile_snapshot(w,&profile,NULL)==LIE_OK);
    assert(profile.fp8_budget_denials==2u&&!profile.fp8_stages&&!profile.fp8_hits);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);
    /* A registered joined Q8 projection has its own cache key. The original
     * first-child cache and the joined cache may coexist; a forged span or
     * a suffix containing F32 rates cannot stage through either key. */
    catalogue();w=make_owner();w->loaded=1u;
    tensors[2]=(lie_gguf_tensor_info){.type=LIE_GGUF_Q8_0,.rank=2u,
        .dimensions={64u,128u},.data_bytes=128u*2u*34u};
    tensors[3]=tensors[2];candidate=(lie_qwen4exp_tensor){.index=2u,.info=tensors+2};
    allocation_bytes=2u*tensors[2].data_bytes;
    fp8_allocation_bytes=128u*64u+128u*2u;
    w->resident_bytes=allocation_bytes;w->fp8_prefill_budget_bytes=3u*fp8_allocation_bytes;
    w->resident_budget_bytes=w->resident_bytes+w->fp8_prefill_budget_bytes;
    b=w->projection_bundles;
    *b=(projection_bundle){.indices={2u,3u},.count=2u,
        .offsets={0u,128u*2u*34u},.bytes=allocation_bytes};
    assert(lie_cuda_memory_allocate(w->memory,allocation_bytes,&b->storage.data,NULL)==LIE_OK);
    b->storage.bytes=allocation_bytes;w->spans[2]=(lie_cuda_span){b->storage.data,tensors[2].data_bytes};
    w->spans[3]=(lie_cuda_span){(unsigned char *)b->storage.data+tensors[2].data_bytes,tensors[3].data_bytes};
    lie_cuda_qwen4exp_tensor_view joined={.encoded=b->storage,.type=LIE_GGUF_Q8_0,
        .rank=2u,.dimensions={64u,256u},.owner=w,.source=&candidate};
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_view(w,&candidate,stream,&fp8,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(&joined,stream,&reused,NULL)==LIE_OK);
    assert(reused.n==256u&&reused.fp8_weights.data!=fp8.fp8_weights.data&&live==3u);
    void *joined_cache=reused.fp8_weights.data;
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(&joined,stream,&reused,NULL)==LIE_OK);
    assert(reused.fp8_weights.data==joined_cache&&live==3u);
    --joined.encoded.bytes;
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(&joined,stream,&reused,NULL)==LIE_UNSUPPORTED);
    ++joined.encoded.bytes;tensors[3].type=LIE_GGUF_F32;
    assert(lie_cuda_qwen4exp_weights_fp8_prefill_projection_view(&joined,stream,&reused,NULL)==LIE_UNSUPPORTED);
    tensors[3].type=LIE_GGUF_Q8_0;fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&live==3u);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);

    /* SP02 owner: one synthetic original-Q2 layer, bounded admission,
     * original spans untouched, retryable retirement. */
    catalogue();config.hidden=256u;config.expert_width=32u;config.experts=1u;
    config.down_logical_width=640u;config.down_physical_width=768u;
    lie_expert_pack_layout iq,q2;
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR,32u,256u,256u,&iq,NULL)==LIE_OK);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,256u,768u,640u,&q2,NULL)==LIE_OK);
    packed_allocation_bytes=iq.packed_bytes+q2.packed_bytes;
    tensors[0]=(lie_gguf_tensor_info){.type=LIE_GGUF_IQ2_XXS,.rank=3u,
        .dimensions={256u,32u,1u},.data_bytes=iq.source_bytes};
    tensors[1]=tensors[0];
    tensors[2]=(lie_gguf_tensor_info){.type=LIE_GGUF_Q2_K,.rank=3u,
        .dimensions={768u,256u,1u},.data_bytes=q2.source_bytes};
    layer.gate_experts=(lie_qwen4exp_tensor){.index=0u,.info=tensors};
    layer.up_experts=(lie_qwen4exp_tensor){.index=1u,.info=tensors+1};
    layer.down_experts=(lie_qwen4exp_tensor){.index=2u,.info=tensors+2};
    w=calloc(1,sizeof(*w));assert(w);w->owner=pthread_self();
    w->model=(const lie_qwen4exp_gguf *)(uintptr_t)0x2000;
    w->memory=(lie_cuda_memory *)(uintptr_t)0x3000;
    w->source=(lie_cuda_weight_source *)(uintptr_t)0x4000;
    w->loaded=1u;w->tensor_count=10u;w->packed_gate_up_kind=LIE_EXPERT_PACK_IQ2_PAIR;
    w->spans=calloc(10,sizeof(*w->spans));w->fp8_prefill=calloc(10,sizeof(*w->fp8_prefill));
    assert(w->spans&&w->fp8_prefill);
    w->resident_bytes=iq.source_bytes*2u+q2.source_bytes;
    w->fp8_prefill_budget_bytes=1u;
    w->resident_budget_bytes=w->resident_bytes+packed_allocation_bytes;
    lie_cuda_qwen4exp_packed_experts_view pv={0};
    unsigned before=allocations;
    assert(lie_cuda_qwen4exp_weights_packed_experts_view(w,0u,&pv,NULL)==LIE_RESOURCE_LIMIT);
    assert(allocations==before&&packed_reads==0u);
    w->resident_budget_bytes++;
    assert(lie_cuda_qwen4exp_weights_packed_experts_view(w,0u,&pv,NULL)==LIE_OK);
    assert(packed_reads==3u&&pv.gate_up.bytes==iq.packed_bytes&&pv.down.bytes==q2.packed_bytes);
    assert(lie_cuda_qwen4exp_weights_packed_experts_view(w,0u,&pv,NULL)==LIE_OK);
    assert(packed_reads==3u);
    assert(lie_cuda_qwen4exp_weights_snapshot(w,&state,NULL)==LIE_OK);
    assert(state.packed_expert_bytes==packed_allocation_bytes&&
        state.resident_bytes==w->resident_bytes+packed_allocation_bytes);
    unsigned char *raw0=malloc((size_t)iq.source_bytes),*raw1=malloc((size_t)iq.source_bytes),
        *raw2=malloc((size_t)q2.source_bytes);
    assert(raw0&&raw1&&raw2);
    assert(lie_expert_unpack(&iq,pv.gate_up.data,(size_t)pv.gate_up.bytes,raw0,raw1,NULL)==LIE_OK);
    assert(lie_expert_unpack(&q2,pv.down.data,(size_t)pv.down.bytes,raw2,NULL,NULL)==LIE_OK);
    for(size_t i=0;i<(size_t)iq.source_bytes;++i) {
        assert(raw0[i]==(unsigned char)(i*37u));
        assert(raw1[i]==(unsigned char)(i*37u+19u));
    }
    for(size_t i=0;i<(size_t)q2.source_bytes;++i)
        assert(raw2[i]==(unsigned char)(i*37u+38u));
    free(raw0);free(raw1);free(raw2);
    fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_packed_experts_release(w,0u,NULL)==LIE_BACKEND_FAILED);
    assert(w->packed_experts[0].allocation.data&&w->packed_expert_bytes==packed_allocation_bytes);
    assert(lie_cuda_qwen4exp_weights_packed_experts_release(w,0u,NULL)==LIE_OK);
    assert(!w->packed_expert_bytes&&!live);
    /* SP03 may retain only the IQ2 pair; source tensors and Q2 down stay raw. */
    packed_allocation_bytes=iq.packed_bytes;
    lie_cuda_span pair={0},again={0};
    const unsigned reads_before=packed_reads;
    assert(lie_cuda_qwen4exp_weights_packed_gate_up_view(w,0u,&pair,NULL)==LIE_OK);
    assert(pair.bytes==iq.packed_bytes&&packed_reads==reads_before+2u&&live==1u);
    assert(w->packed_gate_up[0].ready);
    assert(lie_cuda_qwen4exp_weights_packed_gate_up_view(w,0u,&again,NULL)==LIE_OK);
    assert(again.data==pair.data&&packed_reads==reads_before+2u);
    raw0=malloc((size_t)iq.source_bytes);raw1=malloc((size_t)iq.source_bytes);
    assert(raw0&&raw1);
    assert(lie_expert_unpack(&iq,pair.data,(size_t)pair.bytes,
        raw0,raw1,NULL)==LIE_OK);
    for(size_t i=0;i<(size_t)iq.source_bytes;++i) {
        assert(raw0[i]==(unsigned char)(i*37u));
        assert(raw1[i]==(unsigned char)(i*37u+19u));
    }
    free(raw0);free(raw1);
    assert(lie_cuda_qwen4exp_weights_snapshot(w,&state,NULL)==LIE_OK);
    assert(state.packed_expert_bytes==iq.packed_bytes);
    fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_packed_gate_up_release(w,0u,NULL)==LIE_BACKEND_FAILED);
    assert(w->packed_gate_up[0].allocation.data==pair.data);
    assert(lie_cuda_qwen4exp_weights_packed_gate_up_release(w,0u,NULL)==LIE_OK);
    assert(!w->packed_expert_bytes&&!live);
    /* With both consumers packed, no raw GPU allocation is admitted. Verify
     * catalogue identity, metadata-only views, accounting and checked close. */
    uint64_t replacement=0u,packed_storage=0u;
    assert(packed_resident_plan(w->model,3u,LIE_EXPERT_PACK_IQ2_PAIR,&replacement,&packed_storage,NULL)==LIE_OK);
    assert(replacement==iq.source_bytes*2u+q2.source_bytes);
    assert(packed_resident_plan(w->model,4u,LIE_EXPERT_PACK_IQ2_PAIR,&replacement,&packed_storage,NULL)==LIE_INVALID);
    w->packed_resident=3u;w->resident_bytes=0u;
    packed_allocation_bytes=iq.packed_bytes+q2.packed_bytes;
    w->resident_budget_bytes=packed_allocation_bytes+w->fp8_prefill_budget_bytes;
    assert(lie_cuda_qwen4exp_weights_packed_experts_view(w,0u,&pv,NULL)==LIE_OK);
    lie_cuda_qwen4exp_tensor_view view={0};
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.gate_experts,&view,NULL)==LIE_OK);
    assert(view.packed_only==LIE_EXPERT_PACK_IQ2_PAIR&&!view.encoded.data&&!view.encoded.bytes);
    assert(view.type==LIE_GGUF_IQ2_XXS&&view.dimensions[0]==256u&&view.dimensions[1]==32u);
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.down_experts,&view,NULL)==LIE_OK);
    assert(view.packed_only==LIE_EXPERT_PACK_Q2_DOWN&&view.dimensions[0]==768u);
    assert(lie_cuda_qwen4exp_weights_snapshot(w,&state,NULL)==LIE_OK);
    assert(state.packed_resident==3u&&state.resident_bytes==packed_allocation_bytes);
    w->failed=1u;
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.down_experts,&view,NULL)==LIE_INVALID);
    fail_retire=1u;
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&live==1u);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w);
    exact_bf16_preparation();
    puts("Qwen4Exp weight owner: exact BF16 views and synthetic sidecar/bundle retirement PASS (HOST ONLY)");
    return 0;
}

lie_status lie_cuda_ds4_dense_handle_close(void **handle,lie_error *e) {
    (void)e;assert(handle);++dense_close_calls;if(dense_close_fail)return LIE_BACKEND_FAILED;*handle=NULL;return LIE_OK;
}
