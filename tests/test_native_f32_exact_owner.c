/* SPDX-License-Identifier: MIT */
/* Actual owner/query/checked close, synthetic HOST allocation only. */
#define main original_bundle_fixture_main
#include "test_qwen4exp_weight_bundles.c"
#undef main

static void *wrong_thread(void *opaque) {
    const lie_cuda_qwen4exp_tensor_view *v=opaque;
    lie_cuda_span out={(void *)(uintptr_t)16u,19u},saved=out;
    assert(lie_cuda_qwen4exp_weights_native_f32_exact(v,&out,NULL)==LIE_WRONG_OWNER);
    assert(out.data==saved.data&&out.bytes==saved.bytes);return NULL;
}
static void native_owner(unsigned inexact,unsigned reclaim,unsigned refuse_allocation) {
    catalogue();
    for(unsigned j=5u;j<=6u;++j) {
        tensors[j].type=LIE_GGUF_F32;tensors[j].data_bytes=UINT64_C(48)*2560u*4u;
    }
    tensors[8u]=(lie_gguf_tensor_info){.name="router",.type=LIE_GGUF_F32,.rank=2u,
        .dimensions={2560u,512u},.data_bytes=UINT64_C(512)*2560u*4u};
    layer.router=(lie_qwen4exp_tensor){.index=8u,.info=tensors+8u};
    allocation_bytes=UINT64_C(16384)*80u*34u+UINT64_C(96)*2560u*4u;
    lie_cuda_qwen4exp_weights *w=make_owner();
    projection_bundle *b=w->projection_bundles;
    for(unsigned i=0;i<b->count;++i)
        assert(upload_projection_bundle_tensor(w,b,b->indices[i],tensors+b->indices[i],NULL)==LIE_OK);
    /* Router raw span identity only: not dereferenced or retired by this
     * fixture's four-entry raw bundle owner. Real storage is always opaque. */
    w->spans[8u]=(lie_cuda_span){(void *)(uintptr_t)0x50000000u,tensors[8u].data_bytes};
    w->loaded=1u;
    w->loaded_bytes=w->resident_bytes=allocation_bytes+tensors[8u].data_bytes;
    uint64_t device=0,host=0;
    assert(lie_cuda_qwen4exp_weights_native_f32_price(w->model,&device,&host,NULL)==LIE_OK);
    assert(device==UINT64_C(608)*2560u*2u&&host==10u+UINT64_C(512)*2560u*6u+
        3u*sizeof(lie_native_f32_exact));
    const uint64_t debit=device+host;
    packed_allocation_bytes=device;
    w->resident_budget_bytes=w->resident_bytes+device-1u;
    native_probe=1u;native_inexact=inexact;
    assert(lie_cuda_qwen4exp_weights_native_f32_prepare(w,device,debit,NULL)==LIE_RESOURCE_LIMIT);
    assert(!w->native_f32_lookup&&!w->native_f32.allocation.data);
    ++w->resident_budget_bytes;
    const unsigned drained=native_drains;
    fail_allocate=refuse_allocation;
    assert(lie_cuda_qwen4exp_weights_native_f32_prepare(w,device,debit,NULL)==LIE_OK);
    fail_allocate=0u;
    if(refuse_allocation) {
        unsigned loan_token;
        const struct lie_cuda_qwen4exp_runtime *loan=(void *)&loan_token;
        uint32_t resident=1u;
        assert(native_drains==drained&&!w->failed&&!w->native_f32_lookup&&!w->native_f32.allocation.data);
        assert(w->resident_bytes==w->resident_budget_bytes-device&&w->loaded_bytes==w->resident_bytes);
        assert(lie_cuda_qwen4exp_weights_native_f32_claim(w,loan,debit,&resident,NULL)==LIE_OK&&resident==0u);
        assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);
        native_probe=0u;
        return;
    }
    assert(native_drains-drained==2u-inexact);
    assert(w->loaded_bytes==w->resident_bytes&&w->resident_bytes==w->resident_budget_bytes);
    assert(w->native_f32.count==2u&&w->native_f32.entries[0].indices[0]==8u&&
        w->native_f32.entries[1].indices[0]==5u&&w->native_f32.entries[1].indices[1]==6u);
    assert(lie_cuda_qwen4exp_weights_native_f32_prepare(w,device,debit,NULL)==LIE_INVALID);
    lie_cuda_qwen4exp_tensor_view router={0},joined={0},child={0};
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.router,&router,NULL)==LIE_OK);
    assert(lie_cuda_qwen4exp_weights_view(w,&layer.recurrent[5],&child,NULL)==LIE_OK);
    joined=child;joined.dimensions[1]=96u;joined.encoded.bytes*=2u;
    lie_cuda_span compact={0};
    assert(lie_cuda_qwen4exp_weights_native_f32_exact(&router,&compact,NULL)==LIE_OK&&
        compact.data&&compact.bytes==router.encoded.bytes/2u);
    assert(lie_cuda_qwen4exp_weights_native_f32_exact(&joined,&compact,NULL)==LIE_OK);
    assert(inexact?(!compact.data&&!compact.bytes):(compact.data&&compact.bytes==joined.encoded.bytes/2u));
    assert(lie_cuda_qwen4exp_weights_native_f32_exact(&child,&compact,NULL)==LIE_OK&&!compact.data&&!compact.bytes);
    pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_thread,&joined));assert(!pthread_join(thread,NULL));
    for(unsigned i=0;i<16u;++i) {
        lie_cuda_qwen4exp_tensor_view v=joined;
        compact=(lie_cuda_span){(void *)(uintptr_t)16u,19u};
        const lie_cuda_span saved=compact;
        if(i==0u)v.encoded.bytes--;
        if(i==1u)v.encoded.data=(unsigned char *)v.encoded.data+16u;
        if(i==2u)v.dimensions[0]++;
        if(i==3u)v.dimensions[1]++;
        if(i==4u)v.dimensions[2]++;
        if(i==5u)v.source=&layer.router;
        if(i==6u)v.owner=NULL;
        if(i==7u)v.packed_only=1u;
        if(i==8u)v.fp8_prefill_budget_bytes=1u;
        if(i==9u)v.packed_q8_codes.bytes=1u;
        if(i==10u)v.hc_q8_phase_mask=1u;
        if(i==11u)v.rank=1u;
        if(i==12u)v.type=LIE_GGUF_BF16;
        if(i==13u)w->spans[6u].bytes--;
        if(i==14u)w->spans[6u].data=(unsigned char *)w->spans[6u].data+16u;
        if(i==15u)w->failed=1u;
        assert(lie_cuda_qwen4exp_weights_native_f32_exact(&v,&compact,NULL)==LIE_INVALID);
        assert(compact.data==saved.data&&compact.bytes==saved.bytes);
        if(i==13u)w->spans[6u].bytes++;
        if(i==14u)w->spans[6u].data=(unsigned char *)w->spans[6u].data-16u;
        w->failed=0u;
    }
    unsigned loan_token,other_token;
    const struct lie_cuda_qwen4exp_runtime *loan=(void *)&loan_token;
    const struct lie_cuda_qwen4exp_runtime *other=(void *)&other_token;
    uint32_t resident=2u;
    assert(lie_cuda_qwen4exp_weights_native_f32_claim(w,loan,debit-1u,&resident,NULL)==LIE_INVALID&&resident==2u);
    assert(lie_cuda_qwen4exp_weights_native_f32_claim(w,loan,debit,&resident,NULL)==LIE_OK&&resident==1u);
    assert(lie_cuda_qwen4exp_weights_native_f32_claim(w,other,debit,&resident,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_cuda_qwen4exp_weights_native_f32_reclaim(w,other,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_weights_native_f32_release(w,other,NULL)==LIE_INVALID);
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_INVALID&&w);
    void *held=w->native_f32.allocation.data;
    if(reclaim) {
        w->profile.capturing=1u;
        assert(lie_cuda_qwen4exp_weights_native_f32_reclaim(w,loan,NULL)==LIE_INVALID);
        w->profile.capturing=0u;
        fail_retire=1u;
        assert(lie_cuda_qwen4exp_weights_native_f32_reclaim(w,loan,NULL)==LIE_BACKEND_FAILED);
        assert(!w->native_f32.ready&&w->native_f32.allocation.data==held&&
            w->native_f32_runtime==loan&&w->resident_bytes==w->resident_budget_bytes);
        assert(lie_cuda_qwen4exp_weights_native_f32_reclaim(w,loan,NULL)==LIE_OK);
        assert(!w->native_f32_runtime&&!w->native_f32_lookup&&!w->native_f32.allocation.data);
        assert(w->resident_bytes==w->resident_budget_bytes-device&&w->loaded_bytes==w->resident_bytes);
        assert(lie_cuda_qwen4exp_weights_native_f32_exact(&router,&compact,NULL)==LIE_OK&&!compact.data&&!compact.bytes);
        assert(lie_cuda_qwen4exp_weights_native_f32_exact(&joined,&compact,NULL)==LIE_OK&&!compact.data&&!compact.bytes);
        assert(lie_cuda_qwen4exp_weights_native_f32_claim(w,other,debit,&resident,NULL)==LIE_OK&&resident==0u);
        assert(lie_cuda_qwen4exp_weights_native_f32_prepare(w,device,debit,NULL)==LIE_INVALID);
    } else {
        assert(lie_cuda_qwen4exp_weights_native_f32_release(w,loan,NULL)==LIE_OK);
        fail_retire=1u;
        assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_BACKEND_FAILED&&w&&
            !w->native_f32.ready&&w->native_f32.allocation.data==held);
        compact=(lie_cuda_span){(void *)(uintptr_t)16u,19u};
        assert(lie_cuda_qwen4exp_weights_native_f32_exact(&joined,&compact,NULL)==LIE_BACKEND_FAILED);
        assert(compact.data==(void *)(uintptr_t)16u&&compact.bytes==19u);
    }
    assert(lie_cuda_qwen4exp_weights_close(&w,NULL)==LIE_OK&&!w&&!live);
    native_probe=0u;
}
int main(void) {
    assert(original_bundle_fixture_main()==0);
    native_owner(0u,1u,0u);native_owner(1u,0u,0u);native_owner(0u,0u,1u);
    puts("Native FP32 exact owner: indexed loans, workspace reclaim, raw fallback and retryable retirement PASS (HOST ONLY)");
    return 0;
}
