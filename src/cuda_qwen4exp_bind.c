/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_bind.h"
#include <stdio.h>
#include <string.h>

#define LIE_QWEN4EXP_BIND_MAX_VIEWS 25u

typedef enum {
    BIND_NATIVE,
    BIND_Q8,
    BIND_F16,
    BIND_BF16,
    BIND_F32,
    BIND_IQ2,
    BIND_Q2K,
    BIND_Q4K,
    BIND_MXFP4
} bind_encoding;

typedef struct {
    const lie_qwen4exp_tensor *tensor;
    bind_encoding encoding;
} bind_source;

typedef struct {
    lie_cuda_qwen4exp_tensor_view views[LIE_QWEN4EXP_BIND_MAX_VIEWS];
    lie_cuda_qwen4exp_tensor_view norm_views[2];
    lie_cuda_qwen4exp_tensor_view qsa_norm_views[4];
    uint32_t count;
} bind_layer_stage;

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}

static lie_status fail_tensor(lie_error *e, lie_status s,
    const lie_gguf_tensor_info *info, const char *message) {
    if (e) {
        size_t bytes=info?info->name_bytes:0;
        if (bytes>80u) bytes=80u;
        const char *name=info&&info->name?info->name:"<unnamed>";
        snprintf(e->message,sizeof(e->message),
            "Qwen4Exp tensor %.*s: %s (GGUF type %u)",
            (int)bytes,name,message,info?info->type:UINT32_MAX);
    }
    return s;
}

static int native_type(uint32_t type) {
    return type == LIE_GGUF_Q8_0 || type == LIE_GGUF_F32 ||
           type == LIE_GGUF_F16 || type == LIE_GGUF_BF16;
}

static lie_status add_source(bind_source *sources, uint32_t *count,
    const lie_qwen4exp_tensor *tensor, bind_encoding encoding, lie_error *e) {
    if (*count >= LIE_QWEN4EXP_BIND_MAX_VIEWS)
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp layer binding exceeds its fixed view limit");
    sources[*count] = (bind_source){.tensor=tensor,.encoding=encoding};
    ++*count;
    return LIE_OK;
}

static lie_status validate_unbound_aux(const lie_qwen4exp_tensor *tensor,
                                        lie_error *e) {
    if (!tensor || !tensor->info)
        return fail(e, LIE_INVALID, "Qwen4Exp auxiliary tensor is absent from its profile");
    if (!native_type(tensor->info->type))
        return fail(e, LIE_UNSUPPORTED,
                    "Qwen4Exp auxiliary tensor is not in its original dense or float encoding");
    return LIE_OK;
}

static lie_status stage_source(const lie_cuda_qwen4exp_weights *weights,
    const bind_source *source, lie_cuda_qwen4exp_tensor_view *out,
    lie_error *e) {
    if (!source || !source->tensor || !source->tensor->info || !out)
        return fail(e, LIE_INVALID, "Qwen4Exp weight map contains an absent tensor");
    lie_cuda_qwen4exp_tensor_view view={0};
    lie_status s=lie_cuda_qwen4exp_weights_view(weights,source->tensor,&view,e);
    if (s!=LIE_OK) return s;
    const lie_gguf_tensor_info *info=source->tensor->info;
    if ((view.packed_only?
         ((source->encoding!=BIND_IQ2&&source->encoding!=BIND_Q2K)||view.encoded.data||view.encoded.bytes):
         (!view.encoded.data || view.encoded.bytes!=info->data_bytes)) ||
        view.type!=info->type ||
        view.rank!=info->rank || memcmp(view.dimensions,info->dimensions,
            sizeof(view.dimensions))!=0)
        return fail(e,LIE_BACKEND_FAILED,
                    "Qwen4Exp resident view differs from its original GGUF descriptor");
    switch (source->encoding) {
        case BIND_NATIVE:
            if (!native_type(view.type))
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp dense tensor is not Q8_0 or a source float auxiliary");
            break;
        case BIND_Q8:
            if (view.type!=LIE_GGUF_Q8_0)
                return fail_tensor(e,LIE_UNSUPPORTED,info,
                    "dense projection must remain in original Q8_0 encoding");
            break;
        case BIND_F16:
            if (view.type!=LIE_GGUF_F16)
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp hyper-connection injection must retain F16 encoding");
            break;
        case BIND_BF16:
            s=lie_cuda_qwen4exp_weights_bf16_view(weights,source->tensor,&view,e);
            if(s!=LIE_OK)return s;
            if(view.rank!=info->rank ||
               memcmp(view.dimensions,info->dimensions,sizeof(view.dimensions))!=0)
                return fail(e,LIE_BACKEND_FAILED,
                            "Qwen4Exp BF16 cast view dimensions differ from its GGUF source");
            if (view.type!=LIE_GGUF_BF16)
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp tensor must provide TensorFold's BF16 runtime view");
            break;
        case BIND_F32:
            if (view.type!=LIE_GGUF_F32)
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp tensor must retain original F32 encoding");
            break;
        case BIND_IQ2:
            if (view.type!=LIE_GGUF_IQ2_XXS)
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp routed gate/up weights must retain IQ2_XXS encoding");
            break;
        case BIND_Q2K:
            if (view.type!=LIE_GGUF_Q2_K)
                return fail(e,LIE_UNSUPPORTED,
                            "Qwen4Exp routed down weights must retain Q2_K encoding");
            break;
        case BIND_Q4K:
            if (view.type != LIE_GGUF_Q4_K)
                return fail_tensor(e, LIE_UNSUPPORTED, info,
                                   "routed gate/up must retain original Q4_K encoding");
            break;
        case BIND_MXFP4:
            if (view.type != LIE_GGUF_MXFP4)
                return fail_tensor(e, LIE_UNSUPPORTED, info,
                                   "routed down must retain original MXFP4 encoding");
            break;
    }
    *out=view;
    return LIE_OK;
}

static lie_status collect_layer_sources(const lie_qwen4exp_layer *profile,
    const lie_cuda_qwen4exp_decoder_layer *layer, uint32_t q4, bind_source *sources,
    uint32_t *count, lie_error *e) {
    if (!profile || !layer || layer->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI ||
        layer->struct_bytes!=sizeof(*layer) || layer->kind!=profile->kind)
        return fail(e,LIE_INVALID,"Qwen4Exp layer descriptor differs from its validated model schedule");
    if ((profile->kind==LIE_QWEN4EXP_RECURRENT && !layer->operation.recurrent) ||
        (profile->kind==LIE_QWEN4EXP_QSA_ATTENTION && !layer->operation.attention) ||
        (profile->kind!=LIE_QWEN4EXP_RECURRENT &&
         profile->kind!=LIE_QWEN4EXP_QSA_ATTENTION))
        return fail(e,LIE_INVALID,"Qwen4Exp layer descriptor has no operation for its scheduled kind");

    const lie_qwen4exp_tensor *common[]={
        &profile->attn_norm,&profile->attn_down,&profile->attn_up,&profile->attn_inject,
        &profile->ffn_norm,&profile->ffn_down,&profile->ffn_up,&profile->ffn_inject
    };
    const bind_encoding common_encoding[]={
        BIND_NATIVE,BIND_NATIVE,BIND_NATIVE,BIND_F16,
        BIND_NATIVE,BIND_NATIVE,BIND_NATIVE,BIND_F16
    };
    for (uint32_t i=0;i<8;++i) {
        lie_status s=add_source(sources,count,common[i],common_encoding[i],e);
        if (s!=LIE_OK) return s;
    }
    const lie_qwen4exp_tensor *moe[]={
        &profile->router,&profile->gate_experts,&profile->up_experts,&profile->down_experts,
        &profile->shared_router,&profile->shared_gate,&profile->shared_up,&profile->shared_down
    };
    const bind_encoding gate_up = q4 ? BIND_Q4K : BIND_IQ2;
    const bind_encoding moe_encoding[] = {
        q4 ? BIND_F32 : BIND_NATIVE, gate_up, gate_up, q4 ? BIND_MXFP4 : BIND_Q2K,
        q4 ? BIND_F32 : BIND_NATIVE, q4 ? BIND_Q8 : BIND_NATIVE,
        q4 ? BIND_Q8 : BIND_NATIVE, q4 ? BIND_Q8 : BIND_NATIVE
    };
    for (uint32_t i=0;i<8;++i) {
        lie_status s=add_source(sources,count,moe[i],moe_encoding[i],e);
        if (s!=LIE_OK) return s;
    }
    if (profile->kind==LIE_QWEN4EXP_RECURRENT) {
        const bind_encoding encoding[]={BIND_Q8,BIND_Q8,BIND_BF16,BIND_F32,
            BIND_F32,BIND_NATIVE,BIND_NATIVE,BIND_BF16,BIND_Q8};
        for (uint32_t i=0;i<9;++i) {
            lie_status s=add_source(sources,count,&profile->recurrent[i],encoding[i],e);
            if (s!=LIE_OK) return s;
        }
    } else {
        const uint32_t direct[]={0,1,2,3,6,7};
        for (uint32_t i=0;i<10;++i) {
            if (i==4 || i==5 || i==8 || i==9) {
                lie_status s=validate_unbound_aux(&profile->attention[i],e);
                if (s!=LIE_OK) return s;
            }
        }
        for (uint32_t i=0;i<6;++i) {
            lie_status s=add_source(sources,count,&profile->attention[direct[i]],BIND_Q8,e);
            if (s!=LIE_OK) return s;
        }
    }
    return LIE_OK;
}

static void apply_readout(lie_cuda_qwen4exp_hc_readout_args *readout,
    const lie_cuda_qwen4exp_tensor_view *views) {
    readout->norm=views[0];readout->down=views[1];
    readout->up=views[2];readout->inject_weight=views[3];
}

static void apply_layer(const lie_qwen4exp_layer *profile,
    lie_cuda_qwen4exp_decoder_layer *layer,
    const lie_cuda_qwen4exp_tensor_view *views,
    const lie_cuda_qwen4exp_tensor_view *norms,
    const lie_cuda_qwen4exp_tensor_view *qsa_norms) {
    lie_cuda_qwen4exp_hc_readout_args *attention_readout=profile->kind==LIE_QWEN4EXP_RECURRENT ?
        &layer->operation.recurrent->attention_readout :
        &layer->operation.attention->attention_readout;
    apply_readout(attention_readout,views);
    attention_readout->norm=norms[0];
    lie_cuda_qwen4exp_ffn_args *ffn=profile->kind==LIE_QWEN4EXP_RECURRENT ?
        &layer->operation.recurrent->ffn : &layer->operation.attention->ffn;
    apply_readout(&ffn->readout,views+4);
    ffn->readout.norm=norms[1];
    lie_cuda_qwen4exp_moe_args *moe=&ffn->moe;
    moe->router=views[8];moe->gate_experts=views[9];moe->up_experts=views[10];
    moe->down_experts=views[11];moe->shared_router=views[12];
    moe->shared_gate=views[13];moe->shared_up=views[14];moe->shared_down=views[15];
    if (profile->kind==LIE_QWEN4EXP_RECURRENT) {
        lie_cuda_qwen4exp_gdn_args *g=&layer->operation.recurrent->recurrent;
        g->qkv=views[16];g->gate=views[17];g->convolution=views[18];
        g->gdn.convention=LIE_GDN_GGUF_TILED;
        g->dt_bias=views[19];g->a_log=views[20];g->beta=views[21];
        g->alpha=views[22];g->norm=views[23];g->output=views[24];
    } else {
        lie_cuda_qwen4exp_attention_args *a=&layer->operation.attention->attention;
        a->q=views[16];a->k=views[17];a->v=views[18];a->output=views[19];
        a->index_q=views[20];a->index_k=views[21];
        a->prep.q_scale=qsa_norms[0].encoded;
        a->prep.k_scale=qsa_norms[1].encoded;
        a->prep.i_scale=qsa_norms[2].encoded;
        a->index.scale=qsa_norms[3].encoded;
    }
}

lie_status lie_cuda_qwen4exp_decoder_bind_weights(
    const lie_qwen4exp_gguf *model,const lie_cuda_qwen4exp_weights *weights,
    lie_cuda_qwen4exp_decoder_layer *layers,uint32_t layer_count,
    lie_cuda_qwen4exp_ple_args *ple,lie_error *e) {
    if (!model || !weights || !layers || !ple || layer_count!=LIE_QWEN4EXP_Q2_LAYERS ||
        ple->abi_version!=LIE_CUDA_QWEN4EXP_PLE_ABI || ple->struct_bytes!=sizeof(*ple))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp decoder weight binding arguments");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    if (!config || config->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS ||
        config->stored_layers!=LIE_QWEN4EXP_Q2_LAYERS+config->predictor_layers ||
        config->ple_layer>=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Qwen4Exp weight binding requires the validated 48-layer profile");

    const uint32_t q4 = config->down_physical_width == config->expert_width;
    bind_layer_stage staged[LIE_QWEN4EXP_Q2_LAYERS];
    lie_cuda_qwen4exp_tensor_view ple_views[3],ple_norm_views[3];
    memset(staged,0,sizeof(staged));
    for (uint32_t i=0;i<layer_count;++i) {
        const lie_qwen4exp_layer *profile=lie_qwen4exp_gguf_layer(model,i);
        bind_source sources[LIE_QWEN4EXP_BIND_MAX_VIEWS];
        uint32_t count=0;
        lie_status s=collect_layer_sources(profile,&layers[i],q4,sources,&count,e);
        if (s!=LIE_OK) return s;
        staged[i].count=count;
        for (uint32_t j=0;j<count;++j) {
            s=stage_source(weights,&sources[j],&staged[i].views[j],e);
            if (s!=LIE_OK) return s;
        }
        s=lie_cuda_qwen4exp_weights_norm_view(weights,&profile->attn_norm,
            &staged[i].norm_views[0],e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_weights_norm_view(weights,&profile->ffn_norm,
            &staged[i].norm_views[1],e);if(s!=LIE_OK)return s;
        if(profile->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            const uint32_t which[]={4,5,8,9};
            for(uint32_t j=0;j<4;++j) {
                s=lie_cuda_qwen4exp_weights_norm_view(weights,
                    &profile->attention[which[j]],&staged[i].qsa_norm_views[j],e);
                if(s!=LIE_OK)return s;
            }
        }
        if (i==config->ple_layer) {
            s=validate_unbound_aux(&profile->ple[2],e);if(s!=LIE_OK)return s;
            s=validate_unbound_aux(&profile->ple[3],e);if(s!=LIE_OK)return s;
            s=validate_unbound_aux(&profile->ple[4],e);if(s!=LIE_OK)return s;
            s=lie_cuda_qwen4exp_weights_norm_view(weights,&profile->ple[2],&ple_norm_views[0],e);
            if(s!=LIE_OK)return s;
            s=lie_cuda_qwen4exp_weights_norm_view(weights,&profile->ple[3],&ple_norm_views[1],e);
            if(s!=LIE_OK)return s;
            s=lie_cuda_qwen4exp_weights_norm_view(weights,&profile->ple[4],&ple_norm_views[2],e);
            if(s!=LIE_OK)return s;
            s=stage_source(weights,&(bind_source){&profile->ple[0],BIND_Q8},&ple_views[0],e);
            if(s!=LIE_OK)return s;
            s=stage_source(weights,&(bind_source){&profile->ple[1],BIND_Q8},&ple_views[1],e);
            if(s!=LIE_OK)return s;
            s=stage_source(weights,&(bind_source){&profile->ple[5],BIND_BF16},&ple_views[2],e);
            if(s!=LIE_OK)return s;
        }
    }
    /* All source views and schedules are validated. Mutation below is now a
     * deterministic copy, so a bad late layer cannot leave a partial binding. */
    for (uint32_t i=0;i<layer_count;++i)
        apply_layer(lie_qwen4exp_gguf_layer(model,i),&layers[i],staged[i].views,
            staged[i].norm_views,staged[i].qsa_norm_views);
    ple->key_weight=ple_views[0];ple->value_weight=ple_views[1];
    ple->ple.buffers[LIE_PLE_CW]=ple_views[2].encoded;
    ple->ple.buffers[LIE_PLE_NK]=ple_norm_views[0].encoded;
    ple->ple.buffers[LIE_PLE_NQ]=ple_norm_views[1].encoded;
    ple->ple.buffers[LIE_PLE_NC]=ple_norm_views[2].encoded;
    return LIE_OK;
}
