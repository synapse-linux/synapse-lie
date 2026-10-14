/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_workspace.h"
#include "../src/qwen4exp_workspace_bind_internal.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS=3,LAYERS=LIE_QWEN4EXP_Q2_LAYERS };
struct lie_cuda_memory { uint32_t pins; void *stream; };
static lie_qwen4exp_config model_config;
static lie_qwen4exp_layer model_layers[LAYERS];
static lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];
static lie_cuda_qwen4exp_hc_readout_args head_mixer;
static _Alignas(256) uint8_t active_h[ROWS*4u*2560u*2u];
static _Alignas(256) uint8_t active_pss[ROWS*10u*4u*4u];
static _Alignas(256) uint8_t stale_h[ROWS*4u*2560u*2u];
static _Alignas(256) uint8_t stale_pss[ROWS*10u*4u*4u];

static uint64_t round256(uint64_t n) { return (n+255u)&~UINT64_C(255); }
static lie_cuda_qwen4exp_tensor_view q8_view(uintptr_t address,
    uint32_t k,uint32_t n) {
    return (lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)address,(uint64_t)n*(k/32u)*34u},
        .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={k,n}};
}
lie_status lie_cuda_memory_pin(lie_cuda_memory *m,void **out,lie_error *e) {
    (void)e;if(!m||!out)return LIE_INVALID;++m->pins;*out=m->stream;return LIE_OK;
}
lie_status lie_cuda_memory_unpin(lie_cuda_memory *m,lie_error *e) {
    (void)e;if(!m||!m->pins)return LIE_INVALID;--m->pins;return LIE_OK;
}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t n,void **out,lie_error *e) {
    (void)e;if(!m||!out||!n)return LIE_INVALID;*out=aligned_alloc(256,(size_t)round256(n));
    return *out?LIE_OK:LIE_RESOURCE_LIMIT;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e) {
    (void)e;if(!m||!m->pins||!b.data)return LIE_INVALID;free(b.data);return LIE_OK;
}

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m?&model_config:NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {
    return m&&i<LAYERS?&model_layers[i]:NULL;
}
lie_status lie_cuda_qwen4exp_hc_readout_plan(const lie_cuda_qwen4exp_hc_readout_args *a,
    lie_cuda_qwen4exp_hc_readout_sizes *z,lie_error *e) {
    (void)e;if(!a||!z||!a->rows||!a->stream)return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_hc_readout_sizes){.normed_bytes=16,.down_logits_bytes=8,
        .inject_logits_bytes=4,.activation_bytes=8,.up_output_bytes=16,
        .mixed_bytes=16,.injection_bytes=4};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_plan(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_gdn_sizes *z,lie_error *e) {
    (void)e;if(!a||!z)return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_gdn_sizes){.projected_bytes=32,.packed_projection_bytes=32,
        .value_output_bytes=16,.branch_output_bytes=16};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_moe_plan(const lie_cuda_qwen4exp_moe_args *a,
    lie_cuda_qwen4exp_moe_sizes *z,lie_error *e) {
    (void)e;if(!a||!z)return LIE_INVALID;
    *z=(lie_cuda_qwen4exp_moe_sizes){.router_logits_bytes=16,.shared_logit_bytes=4,
        .logits_bytes=16,.expert_id_bytes=16,.route_weight_bytes=16,
        .routed_activation_bytes=64,.shared_gate_logits_bytes=16,
        .shared_up_logits_bytes=16,.shared_activation_bytes=32,.shared_down_bytes=64,
        .expert_output_bytes=256,.route_plan={.members_bytes=16,.items_bytes=32,
            .counts_bytes=4,.rank_bytes=16,.hist_bytes=16}};return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_plan(const lie_cuda_qwen4exp_attention_args *a,
    lie_cuda_qwen4exp_attention_sizes *z,lie_error *e) {
    (void)e;if(!a||!z)return LIE_INVALID;
    uint32_t attention_rows=a->tile_rows?a->tile_rows:a->rows;
    *z=(lie_cuda_qwen4exp_attention_sizes){.q_projection_bytes=16,
        .k_projection_bytes=16,.v_projection_bytes=16,.index_q_projection_bytes=16,
        .index_k_projection_bytes=16,.prep={.projected=32,.q=16,.iq=16,.status=4},
        .index={.scores=32,.pool_status=4,.row_status=16},
        .selection={.ids=16,.counts=4,.sparse=16,.status=4},
        .attention={.partial_o=16,.partial_m=16,.partial_l=16,
            .out=(uint64_t)attention_rows*6144u*2u,
            .plan_status=4,.chunk_status=4,.status=4},
        .gate={.input=(uint64_t)a->gate.rows*6144u*2u,.out=32,.sums=16},
        .branch_output_bytes=16};return LIE_OK;
}
lie_status lie_cuda_ple_layout(const lie_cuda_ple_args *a,lie_cuda_ple_sizes *z,lie_error *e) {
    (void)e;if(!a||!z)return LIE_INVALID;memset(z,0,sizeof(*z));
    z->bytes[LIE_PLE_X]=32;z->bytes[LIE_PLE_XS]=16;z->bytes[LIE_PLE_KEYS]=32;
    z->bytes[LIE_PLE_VALUES]=16;z->bytes[LIE_PLE_NK]=16;z->bytes[LIE_PLE_NQ]=16;
    z->bytes[LIE_PLE_NC]=16;z->bytes[LIE_PLE_CW]=32;z->bytes[LIE_PLE_GATED]=16;
    z->bytes[LIE_PLE_NROW]=16;z->bytes[LIE_PLE_PSS]=12;return LIE_OK;
}

static void init_descriptors(lie_cuda_qwen4exp_decoder_layer *layers,
    lie_cuda_qwen4exp_ple_args *ple,void *model) {
    memset(recurrent,0,sizeof(recurrent));memset(attention,0,sizeof(attention));
    memset(model_layers,0,sizeof(model_layers));
    head_mixer=(lie_cuda_qwen4exp_hc_readout_args){
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
        .struct_bytes=sizeof(head_mixer),.rows=1};
    const uint32_t recurrent_count=LAYERS-12u;
    for(uint32_t i=0;i<LAYERS;++i) {
        model_layers[i].kind=i<recurrent_count?LIE_QWEN4EXP_RECURRENT:LIE_QWEN4EXP_QSA_ATTENTION;
        layers[i]=(lie_cuda_qwen4exp_decoder_layer){.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
            .struct_bytes=sizeof(layers[i]),.kind=model_layers[i].kind};
        if(model_layers[i].kind==LIE_QWEN4EXP_RECURRENT) {
            recurrent[i].abi_version=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI;
            recurrent[i].struct_bytes=sizeof(recurrent[i]);
            recurrent[i].attention_readout.rows=ROWS;
            recurrent[i].attention_readout.stream=model;
            recurrent[i].attention_readout.h=(lie_cuda_span){active_h,sizeof(active_h)};
            recurrent[i].attention_readout.pss=(lie_cuda_span){active_pss,sizeof(active_pss)};
            recurrent[i].recurrent.rows=ROWS;recurrent[i].recurrent.stream=model;
            recurrent[i].recurrent.gdn=(lie_cuda_gdn_args){
                .abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(lie_cuda_gdn_args),
                .mode=LIE_GDN_PREFILL,.rows=ROWS,.nk=16,.nv=48,.epsilon=1e-6f,
                .launch={.abi_version=LIE_CUDA_GDN_ABI,
                    .struct_bytes=sizeof(lie_cuda_gdn_launch),.sms=1,.device=0},
                .stream=model};
            recurrent[i].recurrent.status=(lie_cuda_span){
                (void *)(uintptr_t)(0x8000u+i*16u),4};
            recurrent[i].attention_writeback.stream=model;
            recurrent[i].ffn.readout.rows=ROWS;recurrent[i].ffn.readout.stream=model;
            recurrent[i].ffn.readout.h=(lie_cuda_span){active_h,sizeof(active_h)};
            recurrent[i].ffn.readout.pss=(lie_cuda_span){active_pss,sizeof(active_pss)};
            recurrent[i].ffn.moe.rows=ROWS;recurrent[i].ffn.moe.stream=model;
            recurrent[i].ffn.moe.status=(lie_cuda_span){
                (void *)(uintptr_t)(0x18000u+i*16u),4};
            recurrent[i].ffn.grouped_writeback.stream=model;
            recurrent[i].ffn.grouped_writeback.h=(lie_cuda_span){stale_h,sizeof(stale_h)};
            recurrent[i].ffn.grouped_writeback.hout=(lie_cuda_span){stale_h,sizeof(stale_h)};
            recurrent[i].ffn.grouped_writeback.pss=(lie_cuda_span){stale_pss,sizeof(stale_pss)};
            layers[i].operation.recurrent=&recurrent[i];
        } else {
            attention[i].abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI;
            attention[i].struct_bytes=sizeof(attention[i]);
            attention[i].attention_readout.rows=ROWS;
            attention[i].attention_readout.stream=model;
            attention[i].attention_readout.h=(lie_cuda_span){active_h,sizeof(active_h)};
            attention[i].attention_readout.pss=(lie_cuda_span){active_pss,sizeof(active_pss)};
            attention[i].attention.stream=model;
            attention[i].attention.prep.stream=model;
            attention[i].attention.index.stream=model;
            attention[i].attention.selection.stream=model;
            attention[i].attention.attention.stream=model;
            attention[i].attention.gate.stream=model;
            attention[i].attention.rows=1;
            attention[i].attention.prep.rows=ROWS;
            attention[i].attention.index.rows=1;
            attention[i].attention.selection.rows=1;
            attention[i].attention.tile_rows=1;
            attention[i].attention.tile_control=(lie_cuda_span){
                (void *)(uintptr_t)(0x71000u+i*16u),8};
            lie_cuda_span state_position={
                (void *)(uintptr_t)(0x90000u+i*16u),sizeof(uint32_t)};
            lie_cuda_span tile_position={
                attention[i].attention.tile_control.data,sizeof(uint32_t)};
            attention[i].attention.prep.position=state_position;
            attention[i].attention.index.position=tile_position;
            attention[i].attention.selection.position=tile_position;
            attention[i].attention.attention.position=tile_position;
            attention[i].attention.gate.rows=ROWS;
            attention[i].attention.gate.status=(lie_cuda_span){
                (void *)(uintptr_t)(0x10000u+i*16u),4};
            attention[i].attention_writeback.stream=model;
            attention[i].ffn.readout.rows=ROWS;attention[i].ffn.readout.stream=model;
            attention[i].ffn.readout.h=(lie_cuda_span){active_h,sizeof(active_h)};
            attention[i].ffn.readout.pss=(lie_cuda_span){active_pss,sizeof(active_pss)};
            attention[i].ffn.moe.rows=ROWS;attention[i].ffn.moe.stream=model;
            attention[i].ffn.moe.status=(lie_cuda_span){
                (void *)(uintptr_t)(0x20000u+i*16u),4};
            attention[i].ffn.grouped_writeback.stream=model;
            attention[i].ffn.grouped_writeback.h=(lie_cuda_span){stale_h,sizeof(stale_h)};
            attention[i].ffn.grouped_writeback.hout=(lie_cuda_span){stale_h,sizeof(stale_h)};
            attention[i].ffn.grouped_writeback.pss=(lie_cuda_span){stale_pss,sizeof(stale_pss)};
            layers[i].operation.attention=&attention[i];
        }
    }
    memset(ple,0,sizeof(*ple));ple->abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI;
    ple->struct_bytes=sizeof(*ple);ple->ple.rows=ROWS;ple->ple.stream=model;
    ple->ple.buffers[LIE_PLE_H]=(lie_cuda_span){(void *)(uintptr_t)0x2000,64};
    ple->ple.buffers[LIE_PLE_OUT]=ple->ple.buffers[LIE_PLE_H];
    ple->ple.buffers[LIE_PLE_NK]=(lie_cuda_span){(void *)(uintptr_t)0x3000,16};
    ple->ple.buffers[LIE_PLE_NQ]=(lie_cuda_span){(void *)(uintptr_t)0x4000,16};
    ple->ple.buffers[LIE_PLE_NC]=(lie_cuda_span){(void *)(uintptr_t)0x5000,16};
    ple->ple.buffers[LIE_PLE_CW]=(lie_cuda_span){(void *)(uintptr_t)0x6000,32};
}

int main(void) {
    model_config=(lie_qwen4exp_config){.hidden=2560,.hc_streams=4,
        .trunk_layers=LAYERS,.ple_layer=17,.ple_heads=64,.ple_dimension=160};
    int model,stream_marker;
    lie_cuda_qwen4exp_decoder_layer layers[LAYERS];
    lie_cuda_qwen4exp_ple_args ple;
    init_descriptors(layers,&ple,&stream_marker);
    recurrent[0].attention_readout.down=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x10000000u,3481600u},
        .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={10240u,320u}};
    recurrent[0].recurrent.qkv=q8_view(0x11000000u,2560u,512u);
    recurrent[0].ffn.moe.router=q8_view(0x12000000u,2560u,512u);
    attention[LAYERS-1].attention.q=q8_view(0x13000000u,2560u,512u);
    ple.key_weight=q8_view(0x14000000u,2560u,10240u);
    ple.value_weight=q8_view(0x15000000u,2560u,2560u);
    lie_cuda_qwen4exp_decoder_args decoder={.abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
        .struct_bytes=sizeof(decoder),.rows=ROWS,.layer_count=LAYERS,
        .model=(const lie_qwen4exp_gguf *)&model,.layers=layers,.ple=&ple};
    lie_cuda_qwen4exp_workspace_layout layout;lie_error error={0};
#ifdef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
    /* Real joined GDN widths exceed either separate projection. Planning must
     * reserve the fused shape even when bootstrap starts with fusion off. */
    lie_cuda_qwen4exp_gdn_args saved_gdn=recurrent[0].recurrent;
    for(unsigned q8_rates=0;q8_rates<2;++q8_rates) {
        lie_cuda_qwen4exp_gdn_args *g=&recurrent[0].recurrent;
        g->rows=2048;g->projection_fused=0;
        g->qkv=q8_view(0x20000000u,2560u,10240u);
        g->gate=q8_view(0x24000000u,2560u,6144u);
        g->beta=q8_view(0x26000000u,2560u,48u);g->alpha=g->beta;
        if(!q8_rates){g->beta.type=LIE_GGUF_F32;g->alpha.type=LIE_GGUF_F32;}
        lie_cuda_ds4_dense_sizes joined;
        assert(lie_cuda_ds4_dense_plan(2048,16384+q8_rates*96u,2560,
            LIE_GGUF_Q8_0,LIE_DS4_DENSE_SOURCE,&joined,&error)==LIE_OK);
        assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
        const lie_cuda_qwen4exp_workspace_entry *scratch=NULL;
        for(uint32_t i=0;i<layout.entry_count;++i)
            if(layout.entries[i].request.id==12u*32u)scratch=&layout.entries[i];
        assert(scratch&&scratch->request.alignment>=256u);
        assert(scratch->request.bytes>=joined.scratch_bytes);
    }
    recurrent[0].recurrent=saved_gdn;
    /* The QSA joint is smaller than GDN, so isolate it: an over-sized GDN
     * arena must not mask an omitted QSA projection in this regression. */
    lie_cuda_qwen4exp_attention_args saved_qsa=attention[LAYERS-1].attention;
    attention[LAYERS-1].attention.rows=2048u;
    attention[LAYERS-1].attention.q=q8_view(0x30000000u,2560u,12288u);
    lie_cuda_ds4_dense_sizes qsa_joined;
    assert(lie_cuda_ds4_dense_plan(2048u,13952u,2560u,
        LIE_GGUF_Q8_0,LIE_DS4_DENSE_SOURCE,&qsa_joined,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    const lie_cuda_qwen4exp_workspace_entry *qsa_scratch=NULL;
    for(uint32_t i=0;i<layout.entry_count;++i)
        if(layout.entries[i].request.id==12u*32u)qsa_scratch=&layout.entries[i];
    assert(qsa_scratch&&qsa_scratch->request.alignment>=256u);
    assert(qsa_scratch->request.bytes>=qsa_joined.scratch_bytes);
    attention[LAYERS-1].attention=saved_qsa;
#endif

    attention[LAYERS-1].attention.rows=ROWS; /* Cohort-sized pool status loan. */
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    assert(layout.entry_count>40&&layout.entry_count<128);
    const uint64_t recurrent_bytes[]={32,32,16,16,2304,24576,24576,36864,576,576,36864};
    for(uint32_t slot=0;slot<sizeof(recurrent_bytes)/sizeof(recurrent_bytes[0]);++slot) {
        const lie_cuda_qwen4exp_workspace_entry *entry=NULL;
        for(uint32_t i=0;i<layout.entry_count;++i)
            if(layout.entries[i].request.id==2u*32u+slot)entry=&layout.entries[i];
        assert(entry&&entry->request.bytes==recurrent_bytes[slot]);
    }
    const lie_cuda_qwen4exp_workspace_entry *words=NULL;
    const lie_cuda_qwen4exp_workspace_entry *qsa_ffn_normed=NULL;
    for(uint32_t i=0;i<layout.entry_count;++i)
        if(layout.entries[i].request.id==10u*32u)words=&layout.entries[i];
        else if(layout.entries[i].request.id==7u*32u)qsa_ffn_normed=&layout.entries[i];
    assert(words&&words->request.first_use==0u&&words->request.last_use==3u&&
        words->request.bytes==(uint64_t)ROWS*64u*160u*2u);
    assert(qsa_ffn_normed&&qsa_ffn_normed->request.first_use==2u&&
        qsa_ffn_normed->request.last_use==4u);
    const lie_cuda_qwen4exp_workspace_entry *attention_normed=NULL;
    for(uint32_t i=0;i<layout.entry_count;++i) {
        assert(layout.entries[i].request.id!=1u*32u);
        assert(layout.entries[i].request.id!=5u*32u);
        if(layout.entries[i].request.id==13u*32u)attention_normed=&layout.entries[i];
    }
    assert(attention_normed&&attention_normed->request.first_use==0u&&
        attention_normed->request.last_use==4u);
    for(uint32_t i=0;i<layout.entry_count;++i) {
        const lie_cuda_qwen4exp_workspace_entry *other=&layout.entries[i];
        if(other==attention_normed)continue;
        assert(attention_normed->offset+attention_normed->request.bytes<=other->offset||
            other->offset+other->request.bytes<=attention_normed->offset);
    }
    for(uint32_t i=0;i<layout.entry_count;++i) {
        const lie_cuda_qwen4exp_workspace_entry *other=&layout.entries[i];
        if(other==words)continue;
        if(words->request.first_use<=other->request.last_use&&
           other->request.first_use<=words->request.last_use)
            assert(words->offset+words->request.bytes<=other->offset||
                other->offset+other->request.bytes<=words->offset);
    }
    void *wrong_stream=&error;
    attention[LAYERS-1].attention.gate.stream=wrong_stream;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_INVALID);
    attention[LAYERS-1].attention.gate.stream=&stream_marker;
    lie_cuda_span saved_tile_control=attention[LAYERS-1].attention.tile_control;
    attention[LAYERS-1].attention.tile_control=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_INVALID);
    attention[LAYERS-1].attention.tile_control=saved_tile_control;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    const lie_cuda_qwen4exp_workspace_entry *attention_out=NULL;
    const lie_cuda_qwen4exp_workspace_entry *head_up_output=NULL;
    const lie_cuda_qwen4exp_workspace_entry *qsa_ffn_final=NULL;
    const lie_cuda_qwen4exp_workspace_entry *q8_partials=NULL;
    for(uint32_t i=0;i<layout.entry_count;++i)
        if(layout.entries[i].request.id==6u*32u+19u)attention_out=&layout.entries[i];
        else if(layout.entries[i].request.id==11u*32u)head_up_output=&layout.entries[i];
        else if(layout.entries[i].request.id==7u*32u)qsa_ffn_final=&layout.entries[i];
        else if(layout.entries[i].request.id==12u*32u)q8_partials=&layout.entries[i];
    assert(attention_out&&attention_out->request.bytes==(uint64_t)ROWS*6144u*2u);
    assert(head_up_output&&head_up_output->request.first_use==4u&&
        head_up_output->request.last_use==4u&&
        head_up_output->request.bytes==(uint64_t)ROWS*10240u*2u);
    assert(qsa_ffn_final&&qsa_ffn_final->request.last_use==4u&&
        (head_up_output->offset+head_up_output->request.bytes<=qsa_ffn_final->offset||
         qsa_ffn_final->offset+qsa_ffn_final->request.bytes<=head_up_output->offset));
    uint64_t expected_q8_partials=0u;uint32_t expected_q8_split=0u;
    assert(lie_cuda_q8_0_mm_partial_bytes(ROWS,320u,10240u,
        &expected_q8_partials,&expected_q8_split,&error)==LIE_OK);
#ifdef LIE_Q8_K64_DECODE
    uint64_t expected_k64_partials=0u;uint32_t expected_k64_split=0u;
    assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(ROWS,320u,10240u,
        &expected_k64_partials,&expected_k64_split,&error)==LIE_OK);
    if(expected_k64_partials>expected_q8_partials)
        expected_q8_partials=expected_k64_partials;
    const uint32_t projection_shapes[][2]={{2560u,512u},{2560u,10240u},
        {2560u,2560u},{10240u,320u}};
    for(uint32_t i=0;i<sizeof(projection_shapes)/sizeof(projection_shapes[0]);++i) {
        uint64_t source_bytes=0u,k64_bytes=0u;uint32_t source_split=0u,k64_split=0u;
        assert(lie_cuda_q8_0_mm_partial_bytes(ROWS,projection_shapes[i][1],
            projection_shapes[i][0],&source_bytes,&source_split,&error)==LIE_OK);
        assert(lie_cuda_q8_0_mm_k64_decode_partial_bytes(ROWS,
            projection_shapes[i][1],projection_shapes[i][0],&k64_bytes,
            &k64_split,&error)==LIE_OK);
        if(source_bytes>expected_q8_partials)expected_q8_partials=source_bytes;
        if(k64_bytes>expected_q8_partials)expected_q8_partials=k64_bytes;
    }
#else
    assert(expected_q8_partials==32u*ROWS*320u*4u);
#endif
    assert(q8_partials&&q8_partials->request.first_use==0u&&
        q8_partials->request.last_use==4u&&
        q8_partials->request.bytes==expected_q8_partials);
    lie_cuda_memory memory={.stream=&stream_marker};
    lie_cuda_qwen4exp_workspace *owner=NULL;
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&layout,&owner,&error)==LIE_OK);
    head_mixer.rows=2u; /* Per-slot head rows over the joined decoder rows. */
    static lie_qwen4exp_workspace_bind_stage staging[LAYERS];
    memset(staging,0xa5,sizeof(staging));
    assert(lie_qwen4exp_workspace_decoder_bind_staged(&decoder,&head_mixer,
        &ple,owner,&layout,staging,LAYERS-1u,&error)==LIE_INVALID);
    assert(!head_mixer.up_output.data);
    /* Cohort workspace loans must be published into the consumed copy. */
    lie_cuda_qwen4exp_ple_args cohort_ple=ple;
    const lie_cuda_qwen4exp_ple_args serial_before=ple;
    decoder.ple=&cohort_ple;
    assert(lie_qwen4exp_workspace_decoder_bind_staged(&decoder,&head_mixer,
        &ple,owner,&layout,staging,LAYERS,&error)==LIE_INVALID);
    lie_status bind_status=lie_qwen4exp_workspace_decoder_bind_staged(&decoder,
        &head_mixer,&cohort_ple,owner,&layout,staging,LAYERS,&error);
    assert(!memcmp(&ple,&serial_before,sizeof(ple)));
    assert(cohort_ple.q8_partials.data);
    /* A live bound window must retain its loans across State/stage binding;
     * attempting to bind it again is a contract error, not a refresh. */
    const lie_cuda_qwen4exp_hc_readout_args bound_head=head_mixer;
    const lie_cuda_qwen4exp_ple_args bound_ple=cohort_ple;
    assert(lie_qwen4exp_workspace_decoder_bind_staged(&decoder,&head_mixer,
        &cohort_ple,owner,&layout,staging,LAYERS,&error)==LIE_INVALID);
    assert(!memcmp(&head_mixer,&bound_head,sizeof(head_mixer)));
    assert(!memcmp(&cohort_ple,&bound_ple,sizeof(cohort_ple)));
    ple=cohort_ple;decoder.ple=&ple;
    if(bind_status!=LIE_OK)fprintf(stderr,"workspace bind: status=%d %s\n",bind_status,error.message);
    assert(bind_status==LIE_OK);
    assert(head_mixer.up_output.data&&
        head_mixer.up_output.bytes==(uint64_t)ROWS*10240u*2u);
    assert(head_mixer.rows==2u);
    assert(head_mixer.q8_partials.data&&
        head_mixer.q8_partials.bytes==q8_partials->request.bytes);
    assert(recurrent[0].attention_readout.q8_partials.data==
        head_mixer.q8_partials.data);
    assert(recurrent[0].recurrent.q8_partials.data==head_mixer.q8_partials.data);
    assert(recurrent[0].ffn.moe.q8_partials.data==head_mixer.q8_partials.data);
    assert(attention[LAYERS-1].attention.q8_partials.data==head_mixer.q8_partials.data);
    assert(ple.q8_partials.data==head_mixer.q8_partials.data);
    /* Multi QSA needs one pooling status per stream (at most one per row). */
    assert(attention[LAYERS-1].attention.index.pool_status.bytes>=(uint64_t)ROWS*4u);
    assert(recurrent[0].attention_readout.normed.data==
        recurrent[1].attention_readout.normed.data);
    assert(recurrent[0].attention_readout.normed.data==
        attention[LAYERS-1].attention_readout.normed.data);
    assert(recurrent[0].attention_writeback.fault.data==recurrent[0].recurrent.status.data &&
        recurrent[0].attention_writeback.fault.bytes==4);
    assert(ple.ple.buffers[LIE_PLE_PSS].data&&ple.ple.buffers[LIE_PLE_PSS].bytes==12);
    assert(ple.ple.buffers[LIE_PLE_PSS].data!=ple.ple.buffers[LIE_PLE_H].data);
    assert(ple.ple.buffers[LIE_PLE_NK].data==(void *)(uintptr_t)0x3000);
    assert(ple.ple.buffers[LIE_PLE_NQ].data==(void *)(uintptr_t)0x4000);
    assert(ple.ple.buffers[LIE_PLE_NC].data==(void *)(uintptr_t)0x5000);
    assert(ple.ple.buffers[LIE_PLE_CW].data==(void *)(uintptr_t)0x6000);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_SUMS].bytes==2304);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_Q].bytes==24576);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_K].bytes==24576);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_V].bytes==36864);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_G].bytes==576);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_BETA].bytes==576);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_Y].bytes==36864);
    assert(attention[LAYERS-1].attention.q_projection.data==
        attention[LAYERS-2].attention.q_projection.data);
    assert(recurrent[0].ffn.moe.x.data==recurrent[0].ffn.readout.mixed.data);
    assert(recurrent[0].ffn.grouped_writeback.expert_outputs.data==
        recurrent[0].ffn.moe.expert_outputs.data);
    assert(recurrent[0].ffn.grouped_writeback.fault.data==
        recurrent[0].ffn.moe.status.data &&
        recurrent[0].ffn.grouped_writeback.fault.bytes==4);
    assert(recurrent[0].ffn.grouped_writeback.rows==ROWS &&
        recurrent[0].ffn.grouped_writeback.stream==recurrent[0].ffn.readout.stream &&
        recurrent[0].ffn.grouped_writeback.h.data==recurrent[0].ffn.readout.h.data &&
        recurrent[0].ffn.grouped_writeback.hout.data==recurrent[0].ffn.readout.h.data &&
        recurrent[0].ffn.grouped_writeback.pss.data==recurrent[0].ffn.readout.pss.data);
    assert(attention[LAYERS-1].attention.attention.q.data==
        attention[LAYERS-1].attention.prep.q.data);
    assert(attention[LAYERS-1].attention.selection.scores.data==
        attention[LAYERS-1].attention.index.scores.data);
    assert(attention[LAYERS-1].attention.gate.input.data==
        attention[LAYERS-1].attention.attention.out.data);
    assert(attention[LAYERS-1].attention.gate.input.bytes==
        (uint64_t)ROWS*6144u*2u);
    assert(attention[LAYERS-1].attention.attention.out.bytes==
        (uint64_t)ROWS*6144u*2u);
    assert(attention[LAYERS-1].attention.prep.position.data!=
        attention[LAYERS-1].attention.tile_control.data);
    assert(attention[LAYERS-1].attention.index.position.data==
        attention[LAYERS-1].attention.tile_control.data);
    assert(attention[LAYERS-1].attention.selection.position.data==
        attention[LAYERS-1].attention.tile_control.data);
    assert(attention[LAYERS-1].attention.attention.position.data==
        attention[LAYERS-1].attention.tile_control.data);
    assert(attention[LAYERS-1].attention_writeback.fault.data==
        attention[LAYERS-1].attention.gate.status.data &&
        attention[LAYERS-1].attention_writeback.fault.bytes==4);
    assert(attention[LAYERS-1].ffn.grouped_writeback.fault.data==
        attention[LAYERS-1].ffn.moe.status.data &&
        attention[LAYERS-1].ffn.grouped_writeback.fault.bytes==4);
    assert(attention[LAYERS-1].ffn.grouped_writeback.rows==ROWS &&
        attention[LAYERS-1].ffn.grouped_writeback.stream==attention[LAYERS-1].ffn.readout.stream &&
        attention[LAYERS-1].ffn.grouped_writeback.h.data==attention[LAYERS-1].ffn.readout.h.data &&
        attention[LAYERS-1].ffn.grouped_writeback.hout.data==attention[LAYERS-1].ffn.readout.h.data &&
        attention[LAYERS-1].ffn.grouped_writeback.pss.data==attention[LAYERS-1].ffn.readout.pss.data);
    assert(ple.ple.buffers[LIE_PLE_X].data&&ple.ple.buffers[LIE_PLE_H].data==(void *)(uintptr_t)0x2000);
    assert(ple.ple.buffers[LIE_PLE_WORDS].data&&
        ple.ple.buffers[LIE_PLE_WORDS].bytes==(uint64_t)ROWS*64u*160u*2u);
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(memory.pins==0);

    /* Decode keeps K/V/G/BETA/SUMS but omits prefill-only Q and Y. */
    init_descriptors(layers,&ple,&stream_marker);
    for(uint32_t i=0;i<LAYERS-12u;++i)
        recurrent[i].recurrent.gdn.mode=LIE_GDN_DECODE;
    decoder.layers=layers;decoder.ple=&ple;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    for(uint32_t i=0;i<layout.entry_count;++i) {
        assert(layout.entries[i].request.id!=2u*32u+5u);
        assert(layout.entries[i].request.id!=2u*32u+10u);
    }
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&layout,&owner,&error)==LIE_OK);
    /* Reuse dirty staging after changing phase; only fresh descriptor copies
     * may reach the commit. No allocation is needed by the staged entry. */
    assert(lie_qwen4exp_workspace_decoder_bind_staged(&decoder,&head_mixer,&ple,
        owner,&layout,staging,LAYERS,&error)==LIE_OK);
    assert(!recurrent[0].recurrent.gdn.buffers[LIE_GDN_Q].data&&
        !recurrent[0].recurrent.gdn.buffers[LIE_GDN_Q].bytes);
    assert(!recurrent[0].recurrent.gdn.buffers[LIE_GDN_Y].data&&
        !recurrent[0].recurrent.gdn.buffers[LIE_GDN_Y].bytes);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_K].bytes==24576);
    assert(recurrent[0].recurrent.gdn.buffers[LIE_GDN_Y].bytes==0);
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(memory.pins==0);

    /* A high-water arena may serve a smaller active operator plan. */
    init_descriptors(layers,&ple,&stream_marker);
    decoder.layers=layers;decoder.ple=&ple;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    lie_cuda_qwen4exp_workspace_request capacity_requests[LIE_CUDA_QWEN4EXP_WORKSPACE_LIMIT];
    for(uint32_t i=0;i<layout.entry_count;++i) {
        capacity_requests[i]=layout.entries[i].request;
        capacity_requests[i].bytes+=256u;
    }
    lie_cuda_qwen4exp_workspace_layout capacity_layout;
    assert(lie_cuda_qwen4exp_workspace_layout_make(capacity_requests,
        layout.entry_count,&capacity_layout,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&capacity_layout,&owner,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_require_layout(owner,&layout,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_decoder_bind(&decoder,&head_mixer,&ple,
        owner,&error)==LIE_OK);
    assert(ple.ple.buffers[LIE_PLE_WORDS].bytes>
        (uint64_t)ROWS*64u*160u*2u);
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(memory.pins==0);

    /* A single undersized request must be rejected before any descriptor changes. */
    init_descriptors(layers,&ple,&stream_marker);
    decoder.layers=layers;decoder.ple=&ple;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    for(uint32_t i=0;i<layout.entry_count;++i)
        capacity_requests[i]=layout.entries[i].request;
    assert(capacity_requests[0].bytes>1u);
    capacity_requests[0].bytes-=1u;
    lie_cuda_qwen4exp_workspace_layout undersized_layout;
    assert(lie_cuda_qwen4exp_workspace_layout_make(capacity_requests,
        layout.entry_count,&undersized_layout,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&undersized_layout,&owner,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_require_layout(owner,&layout,&error)==LIE_BUFFER_SMALL);
    assert(lie_cuda_qwen4exp_workspace_decoder_bind(&decoder,&head_mixer,&ple,
        owner,&error)==LIE_BUFFER_SMALL);
    assert(!recurrent[0].attention_readout.normed.data);
    assert(!ple.ple.buffers[LIE_PLE_WORDS].data);
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
    assert(memory.pins==0);

    init_descriptors(layers,&ple,&stream_marker);
    decoder.layers=layers;decoder.ple=&ple;
    assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
    recurrent[LAYERS-13u].recurrent.projected=(lie_cuda_span){(void *)(uintptr_t)0x9000,32};
    assert(lie_cuda_qwen4exp_workspace_create(&memory,&layout,&owner,&error)==LIE_OK);
    assert(lie_cuda_qwen4exp_workspace_decoder_bind(&decoder,&head_mixer,&ple,
        owner,&error)==LIE_INVALID);
    assert(!recurrent[0].attention_readout.normed.data);
    assert(!recurrent[LAYERS-14u].attention_readout.normed.data);
    assert(recurrent[LAYERS-13u].recurrent.projected.data==(void *)(uintptr_t)0x9000);
    assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);

    /* Source-format dense projections must drive the shared scratch budget,
     * even when their need exceeds every Q8 projection's need. These are
     * synthetic planner descriptors, not a different model profile. */
    const uint32_t native_types[]={LIE_GGUF_F32,LIE_GGUF_F16,LIE_GGUF_BF16};
    for(uint32_t t=0;t<sizeof(native_types)/sizeof(native_types[0]);++t) {
        init_descriptors(layers,&ple,&stream_marker);
        decoder.layers=layers;decoder.ple=&ple;
        lie_cuda_qwen4exp_tensor_view *router=&recurrent[0].ffn.moe.router;
        *router=q8_view(0x20000000u,4096u,2048u);
        router->type=native_types[t];
        router->encoded.bytes=(uint64_t)4096u*2048u*
            (router->type==LIE_GGUF_F32?4u:2u);
        lie_cuda_span original=router->encoded;
        assert(lie_cuda_qwen4exp_workspace_decoder_plan(&decoder,&layout,&error)==LIE_OK);
        const lie_cuda_qwen4exp_workspace_entry *scratch=NULL;
        for(uint32_t i=0;i<layout.entry_count;++i)
            if(layout.entries[i].request.id==12u*32u)scratch=&layout.entries[i];
        assert(scratch&&scratch->request.bytes==8u*ROWS*2048u*4u);
        assert(lie_cuda_qwen4exp_workspace_create(&memory,&layout,&owner,&error)==LIE_OK);
        assert(lie_cuda_qwen4exp_workspace_decoder_bind(&decoder,&head_mixer,
            &ple,owner,&error)==LIE_OK);
        assert(recurrent[0].ffn.moe.q8_partials.bytes>=scratch->request.bytes);
        assert(router->encoded.data==original.data&&router->encoded.bytes==original.bytes);
        assert(lie_cuda_qwen4exp_workspace_close(&owner,&error)==LIE_OK);
        assert(memory.pins==0);
    }
    return 0;
}
