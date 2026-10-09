/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 State.cur/GDNScratch and serial GDN binding order at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained. */
#include "lie/cuda_modelopt_bind.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_span slice(lie_cuda_span owner,uint64_t offset,uint64_t bytes) {
    if(!owner.data || offset>owner.bytes || bytes>owner.bytes-offset ||
       offset>UINTPTR_MAX-(uintptr_t)owner.data)
        return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)owner.data+offset,bytes};
}
static lie_status bind_serial_gdn(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *scratch,const lie_qwen_mlx_config *cfg,
    const lie_cuda_qwen_slot_layout *layout,const lie_cuda_qwen_slot_view *state,
    const lie_cuda_qwen_modelopt_branch_weights *w,uint32_t layer,uint32_t rows,
    const lie_cuda_gdn_launch *launch,
    const lie_cuda_window_shift_launch *shift_launch,
    const lie_cuda_modelopt_gdn_prefill_work *work,
    lie_cuda_modelopt_gdn_args *out,lie_error *e) {
    uint32_t prefill=work!=NULL;
    if(!b || !b->layout || !b->stream || !scratch || !scratch->layout ||
       scratch->stream!=b->stream || !cfg || !layout || !state || !state->cur ||
       !w || !launch || !out || layer>=cfg->layers ||
       (prefill && (!shift_launch || !work->cur || work->cur!=state->cur)) ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->layer_types[layer]!=LIE_QWEN_LINEAR || w->kind!=LIE_QWEN_LINEAR ||
       b->layout->options.prefill!=prefill ||
       scratch->layout->options.prefill!=prefill ||
       !rows || rows>b->layout->options.rows ||
       (!prefill && rows>layout->rows) ||
       rows>scratch->layout->options.rows ||
       layout->linear_layers!=b->layout->linear_layers ||
       cfg->hidden!=b->layout->hidden ||
       (cfg->key_heads!=8 && cfg->key_heads!=16) ||
       cfg->value_heads!=3*cfg->key_heads ||
       cfg->key_dim!=128 || cfg->value_dim!=128 || cfg->conv_kernel!=4 ||
       launch->abi_version!=LIE_CUDA_GDN_ABI ||
       launch->struct_bytes!=sizeof(*launch))
        return bad(e,"ModelOpt serial GDN State or buffer geometry differs");
    uint32_t linear=layout->linear_index[layer];
    uint32_t expected=0;
    for(uint32_t i=0;i<layer;++i)expected+=cfg->layer_types[i]==LIE_QWEN_LINEAR;
    if(linear>=layout->linear_layers || linear!=expected ||
       state->cur[linear]>1)
        return bad(e,"ModelOpt serial GDN current State bank is invalid");
    uint64_t channels=(uint64_t)(2*cfg->key_heads+cfg->value_heads)*128;
    uint64_t projection=(channels+(uint64_t)cfg->value_heads*128+
        2*cfg->value_heads)*2;
    uint64_t recurrent=(uint64_t)cfg->value_heads*128*128*4;
    lie_cuda_gdn_args g={.abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(g),
        .mode=prefill?LIE_GDN_PREFILL:LIE_GDN_DECODE,
        .rows=rows,.nk=cfg->key_heads,
        .nv=cfg->value_heads,.epsilon=(float)cfg->rms_epsilon,
        .launch=*launch,.stream=b->stream};
    lie_cuda_span *p=g.buffers;
    p[LIE_GDN_STATE_IN]=slice(state->rec,
        ((uint64_t)state->cur[linear]*layout->linear_layers+linear)*recurrent,
        recurrent);
    p[LIE_GDN_STATE_OUT]=slice(state->rec,
        ((uint64_t)(1-state->cur[linear])*layout->linear_layers+linear)*recurrent,
        recurrent);
    p[LIE_GDN_K]=prefill?work->k:state->scratch[linear][0];
    p[LIE_GDN_V]=prefill?work->v:state->scratch[linear][1];
    p[LIE_GDN_G]=prefill?work->g:state->scratch[linear][2];
    p[LIE_GDN_BETA]=prefill?work->beta:state->scratch[linear][3];
    p[LIE_GDN_PROJECTION]=slice(b->tensors[LIE_QWB_PROJ],
        (uint64_t)(prefill?0:linear)*b->layout->options.rows*projection,
        (uint64_t)rows*projection);
    p[LIE_GDN_CONV_IN]=slice(state->conv,
        (uint64_t)linear*3*channels*2,3*channels*2);
    p[LIE_GDN_CONV_WEIGHT]=w->parameter[0];
    p[LIE_GDN_A_LOG]=w->parameter[1];
    p[LIE_GDN_DT_BIAS]=w->parameter[2];
    p[LIE_GDN_NORM]=w->parameter[3];
    p[LIE_GDN_OUTPUT]=b->tensors[LIE_QWB_GOUT];
    p[LIE_GDN_SUMS]=b->tensors[LIE_QWB_GXS];
    if(prefill) {
        p[LIE_GDN_Q]=work->q;
        p[LIE_GDN_Y]=work->y;
    }
    lie_cuda_window_shift_serial_args shift={0};
    if(prefill) {
        shift=(lie_cuda_window_shift_serial_args){
            .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,.struct_bytes=sizeof(shift),
            .layers=1,.rows=rows,.max_rows=b->layout->options.rows,.keep=rows,
            .channels=(uint32_t)channels,.taps=3,
            .row_stride=(uint32_t)(projection/2),
            .layer_stride=(uint64_t)b->layout->options.rows*(projection/2),
            .launch=*shift_launch,.stream=b->stream,
            .old=p[LIE_GDN_CONV_IN],.new_rows=b->tensors[LIE_QWB_PROJ]};
    }
    lie_status status=lie_cuda_modelopt_bind_gdn(b,scratch,w,rows,&g,
        prefill?&shift:NULL,prefill?work->cur:NULL,
        prefill?linear:0,prefill?layout->linear_layers:0,out,e);
    if(status!=LIE_OK)return status;
    if(prefill && work->cut_row) {
        out->cut=(lie_cuda_gdn_serial_cut){
            .abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(out->cut),
            .row=work->cut_row,.recurrent=work->cut_rec,
            .convolution=work->cut_conv,.shift=*shift_launch};
        status=lie_cuda_modelopt_gdn_validate(out,e);
    }
    return status;
}

lie_status lie_cuda_modelopt_bind_serial_gdn(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *scratch,const lie_qwen_mlx_config *cfg,
    const lie_cuda_qwen_slot_layout *layout,const lie_cuda_qwen_slot_view *state,
    const lie_cuda_qwen_modelopt_branch_weights *w,uint32_t layer,uint32_t rows,
    const lie_cuda_gdn_launch *launch,lie_cuda_modelopt_gdn_args *out,lie_error *e) {
    return bind_serial_gdn(b,scratch,cfg,layout,state,w,layer,rows,launch,NULL,NULL,out,e);
}

lie_status lie_cuda_modelopt_bind_serial_prefill_gdn(
    const lie_cuda_qwen_buffers_view *b,const lie_cuda_modelopt_scratch_view *scratch,
    const lie_qwen_mlx_config *cfg,const lie_cuda_qwen_slot_layout *layout,
    const lie_cuda_qwen_slot_view *state,const lie_cuda_qwen_modelopt_branch_weights *w,
    uint32_t layer,uint32_t rows,const lie_cuda_gdn_launch *launch,
    const lie_cuda_window_shift_launch *shift_launch,
    const lie_cuda_modelopt_gdn_prefill_work *work,
    lie_cuda_modelopt_gdn_args *out,lie_error *e) {
    return bind_serial_gdn(b,scratch,cfg,layout,state,w,layer,rows,launch,shift_launch,work,out,e);
}

lie_status lie_cuda_modelopt_bind_serial_text_attention(
    const lie_cuda_qwen_buffers_view *b,const lie_cuda_modelopt_scratch_view *scratch,
    const lie_qwen_mlx_config *cfg,const lie_cuda_qwen_slot_layout *layout,
    const lie_cuda_qwen_slot_view *state,const lie_cuda_qwen_modelopt_branch_weights *w,
    lie_cuda_span inv_freq,uint32_t layer,uint32_t rows,uint32_t context,
    uint32_t bits,const lie_cuda_modelopt_attn_work *work,
    lie_cuda_modelopt_attn_args *out,lie_error *e) {
    if(!b || !b->layout || !b->stream || !scratch || !scratch->layout ||
       scratch->stream!=b->stream || !cfg || !layout || !state || !w ||
       !work || !out || layer>=cfg->layers ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->layer_types[layer]!=LIE_QWEN_ATTENTION ||
       w->kind!=LIE_QWEN_ATTENTION ||
       cfg->heads!=24 || cfg->kv_heads!=2 || cfg->head_dim!=256 ||
       cfg->index_heads!=4 || cfg->index_dim!=128 ||
       cfg->index_budget!=2048 || cfg->index_ratio!=4 ||
       !rows || rows>b->layout->options.rows ||
       rows>scratch->layout->options.rows ||
       !context || context<rows || context>b->layout->options.capacity ||
       (bits!=0 && bits!=4 && bits!=8) ||
       cfg->hidden!=b->layout->hidden)
        return bad(e,"ModelOpt serial text attention State or buffer geometry differs");
    uint32_t ai=layout->attention_index[layer],expected=0,total=0;
    for(uint32_t i=0;i<cfg->layers;++i) {
        if(cfg->layer_types[i]==LIE_QWEN_ATTENTION) {
            if(i<layer)++expected;
            ++total;
        }
    }
    uint32_t kv_row=bits==0?1024:bits==8?512:256;
    if(layout->attention_layers!=total || ai>=total || ai!=expected ||
       layout->cache_planes[0].element_bytes!=kv_row ||
       layout->cache_planes[1].element_bytes!=kv_row ||
       layout->cache_planes[2].element_bytes!=(bits?32u:2u) ||
       layout->cache_planes[3].element_bytes!=(bits?32u:2u) ||
       layout->cache_planes[2].block_rows!=(bits?1:0) ||
       layout->cache_planes[3].block_rows!=(bits?1:0))
        return bad(e,"ModelOpt serial attention State layer index is invalid");
    const lie_cuda_span *cache=state->cache[ai];
    if(!cache[4].data || cache[4].bytes%256 ||
       cache[4].bytes/256>UINT32_MAX || cache[4].bytes/256<context)
        return bad(e,"ModelOpt serial attention cache extent is invalid");
    uint32_t cache_capacity=(uint32_t)(cache[4].bytes/256);
    const lie_cuda_span *p=b->tensors;
    uint32_t prefill=b->layout->options.prefill;
    uint32_t tile=prefill?(rows<256?rows:256):rows;
    lie_cuda_span position=prefill?slice(work->tile_control,0,4):state->pos;
    lie_cuda_span sticky=prefill?slice(work->tile_control,4,4):work->attention;
    lie_cuda_modelopt_attn_args a={.prefill=prefill,.tile_rows=prefill?tile:0,
        .cache_capacity=cache_capacity,
        .tile_control=prefill?work->tile_control:(lie_cuda_span){0}};
    a.prep=(lie_cuda_attn_prep_args){.abi_version=LIE_CUDA_ATTN_PREP_ABI,
        .struct_bytes=sizeof(a.prep),.rows=rows,
        .capacity=b->layout->options.capacity,.context=context,.bits=bits,
        .epsilon=(float)cfg->rms_epsilon,.stream=b->stream,.position=state->pos,
        .projected=p[LIE_QWB_PA],.q_scale=w->parameter[0],
        .k_scale=w->parameter[1],.i_scale=w->parameter[2],
        .inv_freq=inv_freq,.q=p[LIE_QWB_Q],.iq=p[LIE_QWB_IQ],
        .k=cache[0],.v=cache[1],
        .k_scales=bits?cache[2]:(lie_cuda_span){0},
        .v_scales=bits?cache[3]:(lie_cuda_span){0},
        .index_keys=cache[4],.status=work->prep};
    a.index=(lie_cuda_qsa_score_args){.abi_version=LIE_CUDA_QSA_SCORE_ABI,
        .struct_bytes=sizeof(a.index),.rows=tile,
        .capacity=a.prep.capacity,.context=context,.budget=2048,
        .epsilon=a.prep.epsilon,.stream=b->stream,.position=position,
        .keys=cache[4],.pooled=cache[5],.queries=a.prep.iq,
        .scale=w->parameter[3],.inv_freq=inv_freq,
        .scores=p[LIE_QWB_ATTN_SCORES],.pool_status=work->pool,
        .row_status=work->row};
    a.selection=(lie_cuda_qsa_select_args){.abi_version=LIE_CUDA_QSA_ABI,
        .struct_bytes=sizeof(a.selection),.rows=tile,
        .capacity=a.prep.capacity,.context=context,.budget=2048,.ratio=4,
        .stream=b->stream,.position=position,.scores=a.index.scores,
        .ids=p[LIE_QWB_ATTN_IDS],.counts=p[LIE_QWB_ATTN_NK],
        .sparse=p[LIE_QWB_ATTN_SPARSE],.status=work->selection};
    a.attention=(lie_cuda_attention_args){.abi_version=LIE_CUDA_ATTENTION_ABI,
        .struct_bytes=sizeof(a.attention),.rows=tile,
        .capacity=a.prep.capacity,.context=context,.bits=bits,
        .stream=b->stream,.position=position,
        .q=a.prep.q,.k=a.prep.k,.v=a.prep.v,
        .k_scales=a.prep.k_scales,.v_scales=a.prep.v_scales,
        .ids=a.selection.ids,.counts=a.selection.counts,
        .sparse=a.selection.sparse,.prep_status=a.prep.status,
        .selection_status=a.selection.status,
        .partial_o=p[LIE_QWB_ATTN_PO],.partial_m=p[LIE_QWB_ATTN_PM],
        .partial_l=p[LIE_QWB_ATTN_PL],
        .out=p[prefill?LIE_QWB_ATTN_O:LIE_QWB_ATTN_OUT],
        .plan_status=work->plan,.chunk_status=work->chunk,
        .status=work->attention};
    a.gate=(lie_cuda_attn_gate_args){.abi_version=LIE_CUDA_ATTN_GATE_ABI,
        .struct_bytes=sizeof(a.gate),.rows=rows,.stream=b->stream,
        .input=a.attention.out,.projected=a.prep.projected,
        .upstream_status=sticky,.out=p[LIE_QWB_GATED],
        .sums=p[LIE_QWB_XS_GATED],.status=work->gate};
    return lie_cuda_modelopt_bind_attention(b,scratch,w,rows,&a,out,e);
}
