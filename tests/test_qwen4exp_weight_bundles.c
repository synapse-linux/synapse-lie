/* SPDX-License-Identifier: MIT */
/* Real bundle planning/retirement, synthetic HOST allocation; no model forward. */
#include "../src/cuda_qwen4exp_weights.c"
#include <assert.h>
static lie_qwen4exp_config config;
static lie_qwen4exp_layer layer;
static lie_gguf_tensor_info tensors[10];
static unsigned allocations,uploads,retirements,live,fail_allocate,fail_upload,fail_retire;
static uint64_t allocation_bytes=UINT64_C(16480)*80*34;
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {assert(m);return &config;}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {assert(m);return i?NULL:&layer;}
const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *m) {assert(m);return (const lie_gguf_file *)(uintptr_t)0x1000;}
const lie_gguf_tensor_info *lie_gguf_tensor_at(const lie_gguf_file *f,size_t i) {assert(f);return i<10?tensors+i:NULL;}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t n,void **out,lie_error *e) {
    (void)e;assert(m&&n==allocation_bytes&&out&&!*out);++allocations;
    if(fail_allocate)return LIE_RESOURCE_LIMIT;
    *out=aligned_alloc(16,(size_t)n);assert(*out);++live;return LIE_OK;
}
lie_status lie_cuda_weight_source_upload(lie_cuda_weight_source *s,const char *name,
    lie_cuda_span destination,lie_error *e) {
    (void)e;assert(s&&name&&destination.data&&destination.bytes);++uploads;
    return uploads==fail_upload?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e) {
    (void)e;assert(m&&live==1&&b.data&&b.bytes==allocation_bytes);++retirements;
    if(fail_retire){fail_retire=0;return LIE_BACKEND_FAILED;}
    free(b.data);--live;return LIE_OK;
}
lie_status lie_cuda_weight_tensor_retire(lie_cuda_weight_tensor **p,lie_error *e) {(void)p;(void)e;assert(0);return LIE_INVALID;}
lie_status lie_cuda_weight_source_close(lie_cuda_weight_source **s,lie_error *e) {(void)e;assert(!live&&s&&*s);*s=NULL;return LIE_OK;}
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
    w->tensor_count=10;w->resident_count=layer.kind==LIE_QWEN4EXP_RECURRENT?4u:5u;w->spans=calloc(10,sizeof(*w->spans));
    w->order=malloc(w->resident_count*sizeof(*w->order));assert(w->spans&&w->order);
    const uint32_t fields[]={0,1,5,6},qsa_fields[]={0,1,2,6,7};
    memcpy(w->order,layer.kind==LIE_QWEN4EXP_RECURRENT?fields:qsa_fields,w->resident_count*sizeof(*w->order));
    assert(collect_projection_bundles(w->model,10,w->projection_bundles,&w->projection_bundle_count,NULL)==LIE_OK);
    assert(w->projection_bundle_count==1);return w;
}
int main(void) {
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
    puts("GDN/QSA raw bundles: adjacent original views, one allocation, partial upload, failed-retire retry and metadata refusal PASS (HOST ONLY)");
    return 0;
}
