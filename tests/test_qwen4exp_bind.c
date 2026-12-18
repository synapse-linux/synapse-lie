/* SPDX-License-Identifier: MIT */
/* CPU-only original-weight binding contract; no CUDA math or model inference. */
#include "lie/cuda_qwen4exp_bind.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

enum { LAYERS=LIE_QWEN4EXP_Q2_LAYERS, TENSORS_PER_LAYER=32 };
static lie_qwen4exp_config config;
static lie_qwen4exp_layer profile[LAYERS];
static lie_gguf_tensor_info info[LAYERS][TENSORS_PER_LAYER];
static uint32_t next_tensor[LAYERS];
static int model_marker,weights_marker;
static uint32_t bf16_view_calls;
static lie_cuda_qwen4exp_recurrent_layer_args recurrent[LAYERS];
static lie_cuda_qwen4exp_attention_layer_args attention[LAYERS];

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m?&config:NULL;
}
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,uint32_t i) {
    return m&&i<LAYERS?&profile[i]:NULL;
}
lie_status lie_cuda_qwen4exp_weights_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *v,lie_error *e) {
    (void)e;
    if(w!=(const lie_cuda_qwen4exp_weights *)&weights_marker||!t||!t->info||!v)
        return LIE_INVALID;
    *v=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)(t->index+0x10000u),t->info->data_bytes},
        .type=t->info->type,.rank=t->info->rank
    };
    memcpy(v->dimensions,t->info->dimensions,sizeof(v->dimensions));
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_bf16_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *v,lie_error *e) {
    (void)e;
    if(w!=(const lie_cuda_qwen4exp_weights *)&weights_marker||!t||!t->info||!v)
        return LIE_INVALID;
    if(t->info->type!=LIE_GGUF_F32 && t->info->type!=LIE_GGUF_F16 &&
       t->info->type!=LIE_GGUF_BF16 && t->info->type!=LIE_GGUF_Q8_0)
        return LIE_UNSUPPORTED;
    ++bf16_view_calls;
    if(t->info->type==LIE_GGUF_BF16) {
        *v=(lie_cuda_qwen4exp_tensor_view){
            .encoded={(void *)(uintptr_t)(t->index+0x10000u),t->info->data_bytes},
            .type=LIE_GGUF_BF16,.rank=t->info->rank};
        memcpy(v->dimensions,t->info->dimensions,sizeof(v->dimensions));
        return LIE_OK;
    }
    uint64_t elements=1;
    for(uint32_t i=0;i<t->info->rank;++i)elements*=t->info->dimensions[i];
    *v=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)(t->index+0x30000u),elements*sizeof(uint16_t)},
        .type=LIE_GGUF_BF16,.rank=t->info->rank};
    memcpy(v->dimensions,t->info->dimensions,sizeof(v->dimensions));
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_norm_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *v,lie_error *e) {
    (void)e;
    if(w!=(const lie_cuda_qwen4exp_weights *)&weights_marker||!t||!t->info||!v)
        return LIE_INVALID;
    uint64_t elements=1;
    for(uint32_t i=0;i<t->info->rank;++i)elements*=t->info->dimensions[i];
    *v=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)(t->index+0x20000u),elements*sizeof(float)},
        .type=LIE_GGUF_F32,.rank=t->info->rank
    };
    memcpy(v->dimensions,t->info->dimensions,sizeof(v->dimensions));
    return LIE_OK;
}

static void tensor_ref(uint32_t layer,lie_qwen4exp_tensor *out,uint32_t type) {
    assert(next_tensor[layer]<TENSORS_PER_LAYER);
    uint32_t n=next_tensor[layer]++;
    lie_gguf_tensor_info *t=&info[layer][n];
    *t=(lie_gguf_tensor_info){.type=type,.rank=2,.dimensions={2560,4},
        .data_bytes=64};
    *out=(lie_qwen4exp_tensor){.index=(size_t)layer*TENSORS_PER_LAYER+n,.info=t};
}

static void tensor_as_hc_norm(lie_qwen4exp_tensor *tensor) {
    lie_gguf_tensor_info *t=(lie_gguf_tensor_info *)tensor->info;
    t->rank=1;t->dimensions[0]=10240;t->dimensions[1]=0;
    t->data_bytes=10240u*4u;
}

static void build_profile(void) {
    config=(lie_qwen4exp_config){.stored_layers=LAYERS+1,.trunk_layers=LAYERS,
        .predictor_layers=1,.ple_layer=17,.full_attention_layers=12,
        .recurrent_layers=LAYERS-12,.expert_width=640u,.down_physical_width=768u};
    for(uint32_t i=0;i<LAYERS;++i) {
        lie_qwen4exp_layer *p=&profile[i];
        p->kind=(i%4u==3u)?LIE_QWEN4EXP_QSA_ATTENTION:LIE_QWEN4EXP_RECURRENT;
        tensor_ref(i,&p->attn_norm,LIE_GGUF_F32);tensor_as_hc_norm(&p->attn_norm);
        tensor_ref(i,&p->attn_down,LIE_GGUF_F16);
        tensor_ref(i,&p->attn_up,LIE_GGUF_F16);
        tensor_ref(i,&p->attn_inject,LIE_GGUF_F16);
        tensor_ref(i,&p->ffn_norm,LIE_GGUF_F32);tensor_as_hc_norm(&p->ffn_norm);
        tensor_ref(i,&p->ffn_down,LIE_GGUF_Q8_0);
        tensor_ref(i,&p->ffn_up,LIE_GGUF_Q8_0);
        tensor_ref(i,&p->ffn_inject,LIE_GGUF_F16);
        tensor_ref(i,&p->router,LIE_GGUF_F32);
        tensor_ref(i,&p->gate_experts,LIE_GGUF_IQ2_XXS);
        tensor_ref(i,&p->up_experts,LIE_GGUF_IQ2_XXS);
        tensor_ref(i,&p->down_experts,LIE_GGUF_Q2_K);
        tensor_ref(i,&p->shared_router,LIE_GGUF_F32);
        tensor_ref(i,&p->shared_gate,LIE_GGUF_Q8_0);
        tensor_ref(i,&p->shared_up,LIE_GGUF_Q8_0);
        tensor_ref(i,&p->shared_down,LIE_GGUF_Q8_0);
        if(p->kind==LIE_QWEN4EXP_RECURRENT) {
            tensor_ref(i,&p->recurrent[0],LIE_GGUF_Q8_0);
            tensor_ref(i,&p->recurrent[1],LIE_GGUF_Q8_0);
            tensor_ref(i,&p->recurrent[2],i%8u==0u?LIE_GGUF_BF16:LIE_GGUF_F32);
            tensor_ref(i,&p->recurrent[3],LIE_GGUF_F32);
            tensor_ref(i,&p->recurrent[4],LIE_GGUF_F32);
            tensor_ref(i,&p->recurrent[5],LIE_GGUF_F32);
            tensor_ref(i,&p->recurrent[6],LIE_GGUF_F32);
            tensor_ref(i,&p->recurrent[7],i%8u==1u?LIE_GGUF_BF16:LIE_GGUF_F16);
            tensor_ref(i,&p->recurrent[8],LIE_GGUF_Q8_0);
        } else {
            for(uint32_t j=0;j<10;++j) {
                tensor_ref(i,&p->attention[j],
                    (j==4||j==5||j==8||j==9)?LIE_GGUF_F32:
                    LIE_GGUF_Q8_0);
                if(j==4||j==5||j==8||j==9) {
                    lie_gguf_tensor_info *norm=(lie_gguf_tensor_info *)p->attention[j].info;
                    norm->rank=1;norm->dimensions[0]=128;norm->dimensions[1]=0;
                    norm->data_bytes=128u*4u;
                }
            }
        }
        if(i==config.ple_layer) {
            tensor_ref(i,&p->ple[0],LIE_GGUF_Q8_0);
            tensor_ref(i,&p->ple[1],LIE_GGUF_Q8_0);
            tensor_ref(i,&p->ple[2],LIE_GGUF_F32);
            tensor_ref(i,&p->ple[3],LIE_GGUF_F32);
            tensor_ref(i,&p->ple[4],LIE_GGUF_F32);
            tensor_as_hc_norm(&p->ple[2]);tensor_as_hc_norm(&p->ple[3]);
            tensor_as_hc_norm(&p->ple[4]);
            tensor_ref(i,&p->ple[5],LIE_GGUF_F32);
            info[i][next_tensor[i]-1u].dimensions[0]=4;
            info[i][next_tensor[i]-1u].dimensions[1]=10240;
            info[i][next_tensor[i]-1u].data_bytes=4u*10240u*4u;
        }
    }
}

static void build_descriptors(lie_cuda_qwen4exp_decoder_layer *layers) {
    for(uint32_t i=0;i<LAYERS;++i) {
        if(profile[i].kind==LIE_QWEN4EXP_RECURRENT) {
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=profile[i].kind,
                .operation.recurrent=&recurrent[i]};
        } else {
            layers[i]=(lie_cuda_qwen4exp_decoder_layer){
                .abi_version=LIE_CUDA_QWEN4EXP_DECODER_ABI,
                .struct_bytes=sizeof(layers[i]),.kind=profile[i].kind,
                .operation.attention=&attention[i]};
        }
    }
}

static void assert_view(lie_cuda_qwen4exp_tensor_view view,
                        const lie_qwen4exp_tensor *source,uint32_t type) {
    assert(view.encoded.data==(void *)(uintptr_t)(source->index+0x10000u));
    assert(view.encoded.bytes==source->info->data_bytes);
    assert(view.type==type&&view.type==source->info->type);
}

static void assert_bf16_view(lie_cuda_qwen4exp_tensor_view view,
                             const lie_qwen4exp_tensor *source) {
    uint64_t elements=1;
    for(uint32_t i=0;i<source->info->rank;++i)elements*=source->info->dimensions[i];
    if(source->info->type==LIE_GGUF_BF16) {
        assert(view.encoded.data==(void *)(uintptr_t)(source->index+0x10000u));
        assert(view.encoded.bytes==source->info->data_bytes);
    } else {
        assert(view.encoded.data==(void *)(uintptr_t)(source->index+0x30000u));
        assert(view.encoded.bytes==elements*sizeof(uint16_t));
    }
    assert(view.type==LIE_GGUF_BF16&&view.rank==source->info->rank);
    assert(memcmp(view.dimensions,source->info->dimensions,sizeof(view.dimensions))==0);
}

static void assert_norm_view(lie_cuda_qwen4exp_tensor_view view,
                             const lie_qwen4exp_tensor *source) {
    uint64_t elements=1;
    for(uint32_t i=0;i<source->info->rank;++i)elements*=source->info->dimensions[i];
    assert(view.encoded.data==(void *)(uintptr_t)(source->index+0x20000u));
    assert(view.encoded.bytes==elements*sizeof(float));
    assert(view.type==LIE_GGUF_F32&&view.rank==source->info->rank);
    assert(memcmp(view.dimensions,source->info->dimensions,sizeof(view.dimensions))==0);
}

int main(void) {
    build_profile();
    lie_cuda_qwen4exp_decoder_layer layers[LAYERS]={0};
    build_descriptors(layers);
    lie_cuda_qwen4exp_ple_args ple={.abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI,
        .struct_bytes=sizeof(ple)};
    lie_error error={0};

    /* A late dense Q2 tensor is rejected before any earlier descriptor changes. */
    lie_gguf_tensor_info *bad=(lie_gguf_tensor_info *)profile[46].recurrent[0].info;
    bad->name="blk.46.ssm_qkv.weight";
    bad->name_bytes=sizeof("blk.46.ssm_qkv.weight")-1u;
    bad->type=LIE_GGUF_IQ2_XXS;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_UNSUPPORTED);
    assert(strstr(error.message,"blk.46.ssm_qkv.weight")!=NULL);
    assert(strstr(error.message,"GGUF type 16")!=NULL);
    assert(recurrent[0].recurrent.qkv.encoded.data==NULL);
    bad->type=LIE_GGUF_Q8_0;

    lie_gguf_tensor_info *bad_indexer=(lie_gguf_tensor_info *)
        profile[3].attention[6].info;
    bad_indexer->type=LIE_GGUF_BF16;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_UNSUPPORTED);
    assert(recurrent[0].recurrent.qkv.encoded.data==NULL);
    bad_indexer->type=LIE_GGUF_Q8_0;

    lie_gguf_tensor_info *bad_gdn_conv=(lie_gguf_tensor_info *)
        profile[0].recurrent[2].info;
    bad_gdn_conv->type=LIE_GGUF_IQ2_XXS;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_UNSUPPORTED);
    assert(recurrent[0].recurrent.qkv.encoded.data==NULL);
    bad_gdn_conv->type=LIE_GGUF_BF16;

    lie_gguf_tensor_info *bad_ple_conv=(lie_gguf_tensor_info *)
        profile[config.ple_layer].ple[5].info;
    bad_ple_conv->type=LIE_GGUF_Q2_K;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_UNSUPPORTED);
    assert(recurrent[0].recurrent.qkv.encoded.data==NULL);
    bad_ple_conv->type=LIE_GGUF_F32;

    uint32_t casts_before=bf16_view_calls;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_OK);
    assert(bf16_view_calls-casts_before==2u*config.recurrent_layers+1u);
    for(uint32_t i=0;i<LAYERS;++i) {
        lie_cuda_qwen4exp_ffn_args *ffn=profile[i].kind==LIE_QWEN4EXP_RECURRENT?
            &recurrent[i].ffn:&attention[i].ffn;
        assert_view(ffn->moe.router,&profile[i].router,LIE_GGUF_F32);
        assert_view(ffn->moe.gate_experts,&profile[i].gate_experts,LIE_GGUF_IQ2_XXS);
        assert_view(ffn->moe.up_experts,&profile[i].up_experts,LIE_GGUF_IQ2_XXS);
        assert_view(ffn->moe.down_experts,&profile[i].down_experts,LIE_GGUF_Q2_K);
        assert_view(ffn->moe.shared_router,&profile[i].shared_router,LIE_GGUF_F32);
        assert_view(ffn->moe.shared_gate,&profile[i].shared_gate,LIE_GGUF_Q8_0);
        assert_view(ffn->moe.shared_up,&profile[i].shared_up,LIE_GGUF_Q8_0);
        assert_view(ffn->moe.shared_down,&profile[i].shared_down,LIE_GGUF_Q8_0);
        assert_view(ffn->readout.down,&profile[i].ffn_down,LIE_GGUF_Q8_0);
        assert_view(ffn->readout.up,&profile[i].ffn_up,LIE_GGUF_Q8_0);
        assert_view(ffn->readout.inject_weight,&profile[i].ffn_inject,LIE_GGUF_F16);
        lie_cuda_qwen4exp_hc_readout_args *attention_readout=
            profile[i].kind==LIE_QWEN4EXP_RECURRENT?
            &recurrent[i].attention_readout:&attention[i].attention_readout;
        assert_norm_view(attention_readout->norm,&profile[i].attn_norm);
        assert_norm_view(ffn->readout.norm,&profile[i].ffn_norm);
        assert_view(attention_readout->up,&profile[i].attn_up,LIE_GGUF_F16);
        assert_view(attention_readout->inject_weight,&profile[i].attn_inject,LIE_GGUF_F16);
        if(profile[i].kind==LIE_QWEN4EXP_RECURRENT) {
            assert_view(recurrent[i].attention_readout.down,&profile[i].attn_down,LIE_GGUF_F16);
            assert(recurrent[i].recurrent.gdn.convention==LIE_GDN_GGUF_TILED);
            assert_view(recurrent[i].recurrent.qkv,&profile[i].recurrent[0],LIE_GGUF_Q8_0);
            assert_view(recurrent[i].recurrent.gate,&profile[i].recurrent[1],LIE_GGUF_Q8_0);
            assert_bf16_view(recurrent[i].recurrent.convolution,&profile[i].recurrent[2]);
            assert_view(recurrent[i].recurrent.dt_bias,&profile[i].recurrent[3],LIE_GGUF_F32);
            assert_view(recurrent[i].recurrent.a_log,&profile[i].recurrent[4],LIE_GGUF_F32);
            assert_view(recurrent[i].recurrent.beta,&profile[i].recurrent[5],LIE_GGUF_F32);
            assert_view(recurrent[i].recurrent.alpha,&profile[i].recurrent[6],LIE_GGUF_F32);
            assert_bf16_view(recurrent[i].recurrent.norm,&profile[i].recurrent[7]);
            assert_view(recurrent[i].recurrent.output,&profile[i].recurrent[8],LIE_GGUF_Q8_0);
        } else {
            assert_view(attention[i].attention_readout.down,&profile[i].attn_down,LIE_GGUF_F16);
            assert_view(attention[i].attention.q,&profile[i].attention[0],LIE_GGUF_Q8_0);
            assert_view(attention[i].attention.k,&profile[i].attention[1],LIE_GGUF_Q8_0);
            assert_view(attention[i].attention.v,&profile[i].attention[2],LIE_GGUF_Q8_0);
            assert_view(attention[i].attention.output,&profile[i].attention[3],LIE_GGUF_Q8_0);
            assert_view(attention[i].attention.index_q,&profile[i].attention[6],LIE_GGUF_Q8_0);
            assert_view(attention[i].attention.index_k,&profile[i].attention[7],LIE_GGUF_Q8_0);
            assert(attention[i].attention.prep.q_scale.data==
                (void *)(uintptr_t)(profile[i].attention[4].index+0x20000u));
            assert(attention[i].attention.prep.q_scale.bytes==128u*sizeof(float));
            assert(attention[i].attention.prep.k_scale.data==
                (void *)(uintptr_t)(profile[i].attention[5].index+0x20000u));
            assert(attention[i].attention.prep.i_scale.data==
                (void *)(uintptr_t)(profile[i].attention[8].index+0x20000u));
            assert(attention[i].attention.index.scale.data==
                (void *)(uintptr_t)(profile[i].attention[9].index+0x20000u));
        }
    }
    assert_view(ple.key_weight,&profile[config.ple_layer].ple[0],LIE_GGUF_Q8_0);
    assert_view(ple.value_weight,&profile[config.ple_layer].ple[1],LIE_GGUF_Q8_0);
    assert(ple.ple.buffers[LIE_PLE_CW].data==
           (void *)(uintptr_t)(profile[config.ple_layer].ple[5].index+0x30000u));
    assert(ple.ple.buffers[LIE_PLE_CW].bytes==4u*10240u*2u);
    for(uint32_t i=0;i<3;++i) {
        size_t index=profile[config.ple_layer].ple[2+i].index;
        assert(ple.ple.buffers[LIE_PLE_NK+i].data==(void *)(uintptr_t)(index+0x20000u));
        assert(ple.ple.buffers[LIE_PLE_NK+i].bytes==10240u*sizeof(float));
    }

    /* Schedule mismatch is also transactional. */
    lie_cuda_qwen4exp_tensor_view before=recurrent[0].recurrent.qkv;
    recurrent[0].recurrent.qkv=(lie_cuda_qwen4exp_tensor_view){0};
    layers[LAYERS-1].kind=LIE_QWEN4EXP_RECURRENT;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        (const lie_qwen4exp_gguf *)&model_marker,
        (const lie_cuda_qwen4exp_weights *)&weights_marker,layers,LAYERS,&ple,&error)
        ==LIE_INVALID);
    assert(recurrent[0].recurrent.qkv.encoded.data==NULL);
    recurrent[0].recurrent.qkv=before;

    config.down_physical_width = config.expert_width;
    build_descriptors(layers);
    for (uint32_t i = 0; i < LAYERS; ++i) {
        ((lie_gguf_tensor_info *)profile[i].gate_experts.info)->type = LIE_GGUF_Q4_K;
        ((lie_gguf_tensor_info *)profile[i].up_experts.info)->type = LIE_GGUF_Q4_K;
        ((lie_gguf_tensor_info *)profile[i].down_experts.info)->type = LIE_GGUF_MXFP4;
    }
    const lie_qwen4exp_gguf *model = (const lie_qwen4exp_gguf *)&model_marker;
    const lie_cuda_qwen4exp_weights *weights =
        (const lie_cuda_qwen4exp_weights *)&weights_marker;
    bad = (lie_gguf_tensor_info *)profile[LAYERS - 1].down_experts.info;
    bad->type = LIE_GGUF_Q2_K;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        model, weights, layers, LAYERS, &ple, &error) == LIE_UNSUPPORTED);
    assert(recurrent[0].ffn.moe.down_experts.type == LIE_GGUF_Q2_K);
    bad->type = LIE_GGUF_MXFP4;
    assert(lie_cuda_qwen4exp_decoder_bind_weights(
        model, weights, layers, LAYERS, &ple, &error) == LIE_OK);
    for (uint32_t i = 0; i < LAYERS; ++i) {
        const lie_cuda_qwen4exp_moe_args *moe =
            profile[i].kind == LIE_QWEN4EXP_RECURRENT ?
            &recurrent[i].ffn.moe : &attention[i].ffn.moe;
        assert_view(moe->gate_experts, &profile[i].gate_experts, LIE_GGUF_Q4_K);
        assert_view(moe->up_experts, &profile[i].up_experts, LIE_GGUF_Q4_K);
        assert_view(moe->down_experts, &profile[i].down_experts, LIE_GGUF_MXFP4);
    }
    return 0;
}
