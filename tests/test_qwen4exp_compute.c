/* SPDX-License-Identifier: MIT */
/* CPU-only composition fixture; no CUDA math or model inference is performed. */
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_qwen4exp_ple_upload.h"
#include <assert.h>
#include <stdint.h>

enum { ROWS=3,LAYERS=LIE_QWEN4EXP_Q2_LAYERS,RECURRENT=36,QSA=12,HIDDEN=2560,
       STATUS_SOURCES=2+2*RECURRENT+2*QSA };
static lie_qwen4exp_config config;
static lie_qwen4exp_global global;
static lie_qwen4exp_layer profile[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[QSA];
static int order[8];
static size_t order_count;
static uint32_t status_reset_calls;
static uint32_t reset_before_model[40];
static uintptr_t reset_status[40];
static uint32_t cohort_status_expected;
static lie_status head_error,status_error,decoder_suffix_error;
static const uint64_t PLE_WORDS_BYTES=(uint64_t)ROWS*16u*160u*2u;

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m?&config:NULL;
}
const lie_qwen4exp_global *lie_qwen4exp_gguf_global(const lie_qwen4exp_gguf *m) {
    return m?&global:NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {
    return m&&i<LAYERS?&profile[i]:NULL;
}
lie_status lie_cuda_qwen4exp_weights_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *v,lie_error *e) {
    (void)e;if(!w||t!=&global.embedding||!v)return LIE_INVALID;
    *v=(lie_cuda_qwen4exp_tensor_view){.encoded={(void *)(uintptr_t)0x100000,UINT64_C(16)*5120},
        .type=LIE_GGUF_BF16,.rank=2,.dimensions={HIDDEN,16}};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_embedding_validate(const lie_cuda_qwen4exp_embedding_args *a,
    lie_cuda_qwen4exp_embedding_sizes *z,lie_error *e) {
    (void)e;if(!a||!z||a->rows!=ROWS||a->vocabulary!=16||a->hidden!=HIDDEN||
       a->copies!=4||!a->table.encoded.data)return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_embedding_sizes){.output_bytes=(uint64_t)ROWS*4*HIDDEN*2};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_embedding_enqueue(const lie_cuda_qwen4exp_embedding_args *a,
    lie_error *e) {(void)e;if(!a)return LIE_INVALID;order[order_count++]=2;return LIE_OK;}
lie_status lie_cuda_qwen4exp_ple_words_upload_enqueue(lie_cuda_span host,
    lie_cuda_span device,uint64_t bytes,void *stream,lie_error *e) {
    (void)e;if(!host.data||!device.data||bytes!=PLE_WORDS_BYTES||!stream||
       status_reset_calls!=RECURRENT+(cohort_status_expected?cohort_status_expected+1u:0u))
        return LIE_INVALID;
    order[order_count++]=1;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_status_reset_enqueue(void *stream,
    lie_cuda_span status,lie_error *e) {
    (void)e;if(stream!=(void *)(uintptr_t)0x4000||status.bytes!=sizeof(uint32_t)||
       (status.data!=(void *)(uintptr_t)0x3210000&&
        status.data!=(void *)(uintptr_t)0x3300000&&
        status.data!=(void *)(uintptr_t)0x3310000&&
        status.data!=(void *)(uintptr_t)0x3320000)||status_reset_calls>=40u)
        return LIE_INVALID;
    reset_before_model[status_reset_calls]=(uint32_t)order_count;
    reset_status[status_reset_calls]=(uintptr_t)status.data;
    ++status_reset_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_decoder_validate(const lie_cuda_qwen4exp_decoder_args *a,
    lie_cuda_qwen4exp_decoder_sizes *z,lie_error *e) {
    (void)e;if(!a||!z||a->rows!=ROWS||a->layer_count!=LAYERS||a->model==NULL||!a->layers||!a->ple)
        return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_decoder_sizes){.rows=ROWS,.layer_count=LAYERS,.ple_layer=17,
        .ple={.tail_candidate_bytes=a->ple_cohort?64u:0u,
            .ple={.bytes={[LIE_PLE_WORDS]=PLE_WORDS_BYTES,
                [LIE_PLE_TAIL]=a->ple_cohort?64u:0u}}}};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_decoder_enqueue(const lie_cuda_qwen4exp_decoder_args *a,
    lie_error *e) {(void)e;if(!a)return LIE_INVALID;order[order_count++]=2;return LIE_OK;}
lie_status lie_cuda_qwen4exp_decoder_enqueue_before_ple(
    const lie_cuda_qwen4exp_decoder_args *a,lie_error *e) {
    (void)e;if(!a)return LIE_INVALID;order[order_count++]=3;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_decoder_enqueue_from_ple(
    const lie_cuda_qwen4exp_decoder_args *a,lie_error *e) {
    (void)e;if(!a)return LIE_INVALID;order[order_count++]=4;return decoder_suffix_error;
}
lie_status lie_cuda_qwen4exp_head_validate(const lie_cuda_qwen4exp_head_args *a,
    lie_cuda_qwen4exp_head_sizes *z,lie_error *e) {
    (void)e;if(!a||!z||!a->model||!a->weights||
       a->mixer.rows!=(cohort_status_expected?ROWS:1u))return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_head_sizes){.mixer={.h_bytes=UINT64_C(4)*HIDDEN*2,
        .pss_bytes=160},.logits_bytes=32};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_head_enqueue(const lie_cuda_qwen4exp_head_args *a,
    lie_error *e) {(void)e;if(!a)return LIE_INVALID;order[order_count++]=5;return head_error;}
lie_status lie_cuda_qwen4exp_status_validate(const lie_cuda_qwen4exp_status_args *a,
    lie_cuda_qwen4exp_status_sizes *z,lie_error *e) {
    (void)e;if(!a||!z||a->source_count!=STATUS_SOURCES+cohort_status_expected||!a->sources||!a->result.data)return LIE_INVALID;
    if(a->sources[0].data!=(void *)(uintptr_t)0x3100000||
       a->sources[1].data!=(void *)(uintptr_t)0x3300000||
       (cohort_status_expected&&a->sources[2].data!=(void *)(uintptr_t)0x3310000)||
       a->result.data!=(void *)(uintptr_t)0x3400000)return LIE_INVALID;
    uint32_t offset=2u+cohort_status_expected;
    for(uint32_t i=0;i<RECURRENT;++i)
        if(a->sources[offset+2u*i].data!=(void *)(uintptr_t)0x3210000||
           a->sources[offset+1u+2u*i].data!=(void *)(uintptr_t)0x3200000)return LIE_INVALID;
    for(uint32_t i=0;i<QSA;++i)
        if(a->sources[offset+2u*RECURRENT+2u*i].data!=
               (void *)(uintptr_t)(0x3220000u+4u*i)||
           a->sources[offset+1u+2u*RECURRENT+2u*i].data!=
               (void *)(uintptr_t)(0x3230000u+4u*i))
            return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_status_sizes){.source_count=a->source_count,.result_bytes=4};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_status_enqueue(const lie_cuda_qwen4exp_status_args *a,
    lie_error *e) {(void)e;if(!a||a->source_count!=STATUS_SOURCES+cohort_status_expected)return LIE_INVALID;order[order_count++]=6;return status_error;}

static lie_cuda_span span(uintptr_t p,uint64_t n) { return (lie_cuda_span){(void *)p,n}; }
int main(void) {
    config=(lie_qwen4exp_config){.hidden=HIDDEN,.vocabulary=16,.stored_layers=LAYERS,
        .trunk_layers=LAYERS,.ple_layer=17,.rms_epsilon=1e-6};
    for(uint32_t i=0;i<LAYERS;++i)
        profile[i].kind=i<RECURRENT?LIE_QWEN4EXP_RECURRENT:LIE_QWEN4EXP_QSA_ATTENTION;
    lie_cuda_qwen4exp_recurrent_layer_args recurrent={0};
    recurrent.attention_readout.rows=ROWS;recurrent.attention_readout.stream=(void *)(uintptr_t)0x4000;
    recurrent.attention_readout.h=span(0x2000000,(uint64_t)ROWS*4*HIDDEN*2);
    recurrent.attention_readout.pss=span(0x2100000,(uint64_t)ROWS*160);
    recurrent.ffn.moe.status=span(0x3200000,4);
    recurrent.recurrent.status=span(0x3210000,4);
    for(uint32_t i=0;i<QSA;++i) {
        attention[i].attention.gate.status=span(0x3220000u+4u*i,4);
        attention[i].ffn.moe.status=span(0x3230000u+4u*i,4);
    }
    lie_cuda_qwen4exp_decoder_layer layers[LAYERS]={0};
    for(uint32_t i=0;i<LAYERS;++i) {
        layers[i]=(lie_cuda_qwen4exp_decoder_layer){
            .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
            .struct_bytes=sizeof(layers[i]),.kind=profile[i].kind};
        if(i<RECURRENT)layers[i].operation.recurrent=&recurrent;
        else layers[i].operation.attention=&attention[i-RECURRENT];
    }
    lie_cuda_qwen4exp_ple_args ple={0};ple.ple.rows=ROWS;
    ple.ple.stream=(void *)(uintptr_t)0x4000;
    ple.ple.buffers[LIE_PLE_STATUS]=span(0x3300000,4);
    ple.ple.buffers[LIE_PLE_WORDS]=span(0x3600000,PLE_WORDS_BYTES);
    ple.ple.buffers[LIE_PLE_H]=span((uintptr_t)recurrent.attention_readout.h.data,
        recurrent.attention_readout.h.bytes);
    ple.ple.buffers[LIE_PLE_OUT]=ple.ple.buffers[LIE_PLE_H];

    int model,weights;
    lie_cuda_qwen4exp_compute_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_COMPUTE_ABI,.struct_bytes=sizeof(a),
        .model=(const lie_qwen4exp_gguf *)&model,
        .weights=(const lie_cuda_qwen4exp_weights *)&weights,
        .embedding={.abi_version=LIE_CUDA_QWEN4EXP_EMBEDDING_ABI,
            .struct_bytes=sizeof(a.embedding),.rows=ROWS,.stream=(void *)(uintptr_t)0x4000,
            .ids=span(0x3000000,(uint64_t)ROWS*4),
            .output=span(0x2000000,(uint64_t)ROWS*4*HIDDEN*2),.status=span(0x3100000,4)},
        .decoder={.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
            .struct_bytes=sizeof(a.decoder),.rows=ROWS,.layer_count=LAYERS,
            .layers=layers,.ple=&ple},
        .head={.abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,.struct_bytes=sizeof(a.head),
            .logits=span(0x3500000,32),
            .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
                .struct_bytes=sizeof(a.head.mixer),.rows=1,.epsilon=1e-6f,
                .stream=(void *)(uintptr_t)0x4000,
                .h=span(0x2000000+2u*4u*HIDDEN*2u,4u*HIDDEN*2u),
                .pss=span(0x2100000+2u*160u,160)}},
        .ple_words_host=span(0x3700000,PLE_WORDS_BYTES),
        .completion_status=span(0x3400000,4)};
    lie_error error={0};lie_cuda_qwen4exp_compute_sizes sizes;
    assert(lie_cuda_qwen4exp_compute_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.embedding.output_bytes==(uint64_t)ROWS*4*HIDDEN*2);
    status_reset_calls=0;
    order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_before_ple(&a,&error)==LIE_OK);
    assert(status_reset_calls==RECURRENT);
    assert(order_count==2&&order[0]==2&&order[1]==3);
    order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple(&a,&error)==LIE_OK);
    assert(order_count==4&&order[0]==1&&order[1]==4&&order[2]==5&&order[3]==6);
    /* Intermediate chunks preserve upload/decoder/status order and do not
     * execute the intentionally failing vocabulary head. */
    head_error=LIE_BACKEND_FAILED;order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(&a,&error)==LIE_OK);
    assert(order_count==3&&order[0]==1&&order[1]==4&&order[2]==6);
    order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple(&a,&error)==LIE_BACKEND_FAILED);
    assert(order_count==3&&order[2]==5);
    head_error=LIE_OK;status_error=LIE_BACKEND_FAILED;order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(&a,&error)==LIE_BACKEND_FAILED);
    assert(order_count==3&&order[2]==6);
    status_error=LIE_OK;decoder_suffix_error=LIE_CANCELLED;order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(&a,&error)==LIE_CANCELLED);
    assert(order_count==2&&order[0]==1&&order[1]==4);
    decoder_suffix_error=LIE_OK;
    status_reset_calls=0;order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue(&a,&error)==LIE_OK);
    assert(status_reset_calls==RECURRENT);
    assert(order_count==6&&order[0]==2&&order[1]==3&&order[2]==1&&
        order[3]==4&&order[4]==5&&order[5]==6);
    a.completion_status=span(0x3500000,4);
    assert(lie_cuda_qwen4exp_compute_validate(&a,&sizes,&error)==LIE_INVALID);
    a.completion_status=span(0x3400000,4);
    a.ple_words_host.bytes--;
    assert(lie_cuda_qwen4exp_compute_validate(&a,&sizes,&error)==LIE_INVALID);
    a.ple_words_host.bytes++;
    a.head.mixer.h=span(0x2000000,4u*HIDDEN*2u);
    assert(lie_cuda_qwen4exp_compute_validate(&a,&sizes,&error)==LIE_INVALID);
    order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_from_ple_no_logits(&a,&error)==LIE_INVALID);
    assert(order_count==0);
    a.head.mixer.h=span(0x2000000+2u*4u*HIDDEN*2u,4u*HIDDEN*2u);
    lie_cuda_qwen4exp_ple_cohort_segment ple_segments[2]={
        {.row_offset=0,.rows=1,.keep=1,.tail=span(0x3810000,64),
         .candidate=span(0x3800000,64),.status=span(0x3300000,4)},
        {.row_offset=1,.rows=2,.keep=1,.tail=span(0x3830000,64),
         .candidate=span(0x3820000,64),.status=span(0x3310000,4)}};
    lie_cuda_qwen4exp_ple_cohort_args cohort={
        .abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI,
        .struct_bytes=sizeof(cohort),.segment_count=2,.segments=ple_segments,
        .layer=ple};
    cohort_status_expected=1;
    cohort.layer.keep=1;cohort.layer.tail_candidate=ple_segments[0].candidate;
    cohort.layer.ple.buffers[LIE_PLE_TAIL]=ple_segments[0].tail;
    a.decoder.ple=&cohort.layer;a.decoder.ple_cohort=&cohort;
    a.head.mixer.rows=ROWS;
    a.head.mixer.h=span(0x2000000,(uint64_t)ROWS*4u*HIDDEN*2u);
    a.head.mixer.pss=span(0x2100000,(uint64_t)ROWS*160u);
    assert(lie_cuda_qwen4exp_compute_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.status.source_count==STATUS_SOURCES+1u);
    status_reset_calls=0;order_count=0;
    assert(lie_cuda_qwen4exp_compute_enqueue_before_ple(&a,&error)==LIE_OK);
    assert(status_reset_calls==RECURRENT+2u);
    assert(reset_status[RECURRENT]==(uintptr_t)ple_segments[0].status.data&&
        reset_status[RECURRENT+1u]==(uintptr_t)ple_segments[1].status.data);
    assert(reset_before_model[RECURRENT]==0u&&reset_before_model[RECURRENT+1u]==0u);
    assert(order_count==2&&order[0]==2&&order[1]==3);
    return 0;
}
