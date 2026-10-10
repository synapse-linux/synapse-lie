/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* PLE tensor naming/geometry follows TensorFold weights.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c. Bounded C17 ownership/I/O are LIE.
 * Copyright (c) 2026 TensorFold contributors; retained MIT notice. */
/* Native HostTable mapping order follows host_table.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Apache-2.0 and pre-0.6 MIT
 * notices are retained in third_party/tensorfold-v061-path. C17 mapping,
 * admission and checked lifetime contracts are LIE-owned. */
#include "lie/qwen_ple_weights.h"
#include "lie/qwen_modelopt_text_weights.h"
#include "lie/qwen_weight_sources.h"
#include "lie/qwen_ple_host.h"
#include "lie/row_read.h"
#include "qwen_weight_names.h"
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE binary32 required");
struct lie_qwen_ple_weights {
    const lie_weight_index *index;const lie_qwen_ngram *ngram;
    lie_qwen_ngram *owned_ngram;
    lie_affine4 *matrix[2],*table[4096];uint64_t ends[4096];
    size_t constant[3],parameter[4],table_scale,table_scale_2,bf16_table[4096],block_table[4096];
    uint32_t wide,taps,shards,head_dim,checked,table_bits,table_only;
    lie_qwen_ple_table_kind table_kind;
    lie_qwen_ple_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static unsigned scalar_bytes(lie_weight_dtype dtype) {
    const unsigned widths[]={0,1,1,1,2,2,2,2,4,4,4,8,8,8,1};
    return dtype>=LIE_WEIGHT_BOOL && dtype<=LIE_WEIGHT_F8_E4M3?widths[dtype]:0;
}
void lie_qwen_ple_weights_close(lie_qwen_ple_weights **p) {
    if(p && *p) { for(unsigned i=0;i<2;++i)lie_affine4_close(&(*p)->matrix[i]);for(unsigned i=0;i<(*p)->shards;++i)lie_affine4_close(&(*p)->table[i]);
        lie_qwen_ngram_destroy(&(*p)->owned_ngram);free(*p);*p=NULL; }
}
lie_status lie_qwen_ple_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,uint32_t ordinal,lie_qwen_ple_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || !c->hidden || c->hidden>65536 || c->hidden%512 || !c->hc_streams || c->hc_streams>8 ||
       (c->hc_streams&(c->hc_streams-1)) || !c->ple_kernel || c->ple_kernel>32 || !c->ngram_shards || c->ngram_shards>4096 ||
       c->bits!=4 || c->group_size!=32 || ordinal>=c->ple_count || ordinal>=LIE_QWEN_MLX_PLE_LAYERS ||
       c->ple_layers[ordinal]>=c->layers || c->ple_layers[ordinal]>=LIE_QWEN_MLX_LAYERS) return fail(e,LIE_INVALID,"Invalid PLE configuration or handle");
    lie_qwen_ple_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate PLE weight binding");
    w->index=idx;w->wide=c->hidden*c->hc_streams;w->taps=c->ple_kernel;w->shards=c->ngram_shards;
    lie_status s=lie_qwen_ngram_create(c,ordinal,&w->owned_ngram,e);if(s!=LIE_OK)goto error;
    w->ngram=w->owned_ngram;
    lie_qwen_ngram_info ni;lie_qwen_ngram_get_info(w->ngram,&ni,e);w->head_dim=ni.head_dim;w->layout.table_rows=ni.rows;
    lie_qwen_weight_names key_names=lie_qwen_weight_names_select(idx);
    const char *names[]={"key_proj","value_proj"};char stem[160],name[240];snprintf(stem,sizeof(stem),"%slayers.%u.ple",key_names.model,c->ple_layers[ordinal]);
    for(unsigned i=0;i<2;++i) {
        snprintf(name,sizeof(name),"%s.%s",stem,names[i]);s=lie_weight_index_affine4(idx,name,&w->matrix[i],e);if(s!=LIE_OK)goto error;
        if(lie_affine4_rows(w->matrix[i])!=(i?c->hidden:w->wide) || lie_affine4_columns(w->matrix[i])!=c->ple_dim) { s=fail(e,LIE_INVALID,"PLE projection differs from configuration");goto error; }
    }
    const char *constants[]={"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"};
    for(unsigned i=0;i<3;++i) {
        snprintf(name,sizeof(name),"%s.ple_embedding.%s",stem,constants[i]);w->constant[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->constant[i]);
        if(!p || p->dtype!=LIE_WEIGHT_I64 || p->rank!=1 || p->shape[0]!=(i?ni.heads:ni.n)) { s=fail(e,LIE_INVALID,"Invalid PLE I64 hash constants");goto error; }
        w->layout.metadata_bytes+=p->bytes;
    }
    const char *parameters[]={"norm_key.weight","norm_query.weight","norm_conv.weight","conv1d.weight"};
    for(unsigned i=0;i<4;++i) {
        snprintf(name,sizeof(name),"%s.%s",stem,parameters[i]);w->parameter[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->parameter[i]);
        if(!p || p->dtype!=LIE_WEIGHT_BF16 || p->shape[0]!=w->wide || (i<3?p->rank!=1:(p->rank!=3 || p->shape[1]!=w->taps || p->shape[2]!=1))) { s=fail(e,LIE_INVALID,"Invalid PLE normalization or convolution weights");goto error; }
        w->layout.payload_bytes+=p->bytes;
    }
    snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.weight_scale",stem);
    w->table_scale=lie_weight_index_find(idx,name);
    if(w->table_scale!=SIZE_MAX) {
        const lie_weight_info *p=lie_weight_index_at(idx,w->table_scale);
        if(!p || !scalar_bytes(p->dtype) || p->bytes!=scalar_bytes(p->dtype)) {s=fail(e,LIE_INVALID,"Expected one PLE table scale element");goto error;}
        for(unsigned i=0;i<p->rank;++i)if(p->shape[i]!=1) {s=fail(e,LIE_INVALID,"Expected one PLE table scale element");goto error;}
        w->layout.payload_bytes+=p->bytes;
    }
    uint64_t total=0;
    for(unsigned i=0;i<w->shards;++i) {
        char weight_name[256];snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.shard_%u",stem,i);
        snprintf(weight_name,sizeof(weight_name),"%s.weight",name);
        if(lie_weight_index_find(idx,weight_name)==SIZE_MAX) {
            snprintf(weight_name,sizeof(weight_name),"%s.ple_embedding.ngram_embedding.shards.%u.weight",stem,i);
            if(lie_weight_index_find(idx,weight_name)!=SIZE_MAX)snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.shards.%u",stem,i);
        }
        char scales_name[256];snprintf(scales_name,sizeof(scales_name),"%s.scales",name);
        size_t weight_index=lie_weight_index_find(idx,weight_name);
        const lie_weight_info *weight=lie_weight_index_at(idx,weight_index);
        snprintf(scales_name,sizeof(scales_name),"%s.weight_scale",name);
        w->block_table[i]=lie_weight_index_find(idx,scales_name);
        lie_qwen_ple_table_kind kind=weight && weight->dtype==LIE_WEIGHT_F8_E4M3?LIE_QWEN_PLE_FP8:
            w->block_table[i]!=SIZE_MAX?LIE_QWEN_PLE_NVFP4:LIE_QWEN_PLE_BF16;
        snprintf(scales_name,sizeof(scales_name),"%s.scales",name);
        if(lie_weight_index_find(idx,scales_name)!=SIZE_MAX)kind=LIE_QWEN_PLE_AFFINE4;
        if(i && kind!=w->table_kind) {s=fail(e,LIE_INVALID,"PLE table shards mix row formats");goto error;}
        w->table_kind=kind;
        if(kind==LIE_QWEN_PLE_AFFINE4) {
            s=lie_weight_index_affine4(idx,name,&w->table[i],e);if(s!=LIE_OK)goto error;
            if(lie_affine4_columns(w->table[i])!=ni.head_dim) { s=fail(e,LIE_INVALID,"PLE table head width differs from configuration");goto error; }
            total+=lie_affine4_rows(w->table[i]);
        } else {
            w->bf16_table[i]=weight_index;
            if(!weight || weight->rank!=2 || !weight->shape[0] || weight->shape[0]>UINT32_MAX ||
               weight->shape[1]!=(kind==LIE_QWEN_PLE_NVFP4?ni.head_dim/2:ni.head_dim) ||
               weight->dtype!=(kind==LIE_QWEN_PLE_BF16?LIE_WEIGHT_BF16:kind==LIE_QWEN_PLE_FP8?LIE_WEIGHT_F8_E4M3:LIE_WEIGHT_U8)) {
                s=fail(e,LIE_INVALID,"Invalid non-affine PLE table rows");goto error;
            }
            if(kind==LIE_QWEN_PLE_NVFP4) {
                const lie_weight_info *block=lie_weight_index_at(idx,w->block_table[i]);
                if(!block || block->dtype!=LIE_WEIGHT_F8_E4M3 || block->rank!=2 ||
                   block->shape[0]!=weight->shape[0] || block->shape[1]!=ni.head_dim/16) {
                    s=fail(e,LIE_INVALID,"Invalid NVFP4 PLE table block scales");goto error;
                }
            }
            total+=weight->shape[0];
        }
        w->ends[i]=total;
    }
    if(total!=ni.rows) { s=fail(e,LIE_INVALID,"PLE table row count differs from derived n-gram layout");goto error; }
    w->table_bits=w->table_kind==LIE_QWEN_PLE_AFFINE4?4:16;
    if(w->table_kind==LIE_QWEN_PLE_NVFP4) {
        snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.weight_scale_2",stem);
        w->table_scale_2=lie_weight_index_find(idx,name);
        if(w->table_scale_2!=SIZE_MAX) {
            const lie_weight_info *p=lie_weight_index_at(idx,w->table_scale_2);
            if(!p || !scalar_bytes(p->dtype) || p->bytes!=scalar_bytes(p->dtype)) {s=fail(e,LIE_INVALID,"Expected one NVFP4 table scale element");goto error;}
            for(unsigned i=0;i<p->rank;++i)if(p->shape[i]!=1) {s=fail(e,LIE_INVALID,"Expected one NVFP4 table scale element");goto error;}
            w->layout.payload_bytes+=p->bytes;
        }
    }
    uint64_t row_bytes=w->table_kind==LIE_QWEN_PLE_AFFINE4?ni.head_dim/2+ni.head_dim/8:
        w->table_kind==LIE_QWEN_PLE_BF16?ni.head_dim*2:w->table_kind==LIE_QWEN_PLE_FP8?ni.head_dim:ni.head_dim/2+ni.head_dim/16;
    w->layout.table_bytes=total*row_bytes;
    s=lie_affine4_plan(w->wide,c->ple_dim,0,&w->layout.key_raw,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(w->wide,c->ple_dim,1,&w->layout.key_frag,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(c->hidden,c->ple_dim,0,&w->layout.value_raw,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(c->hidden,c->ple_dim,1,&w->layout.value_frag,e);if(s!=LIE_OK)goto error;
    w->layout.query_norm_offset=(size_t)w->wide*4;w->layout.conv_norm_offset=(size_t)w->wide*8;w->layout.conv_offset=(size_t)w->wide*12;
    w->layout.parameter_bytes=w->layout.conv_offset+(size_t)w->wide*w->taps*2;
    w->layout.payload_bytes+=w->layout.key_raw.bytes+w->layout.value_raw.bytes;*out=w;return LIE_OK;
error:lie_qwen_ple_weights_close(&w);return s;
}
/* ModelOpt catalogue carries the checkpoint shard spelling and format. Reuse
 * the original mapped HostTable row engine without rebuilding an MLX projection
 * binding or transferring any table payload into the model's GPU owner. */
static lie_status modelopt_component_index(const lie_weight_index *idx,
    const lie_weight_component *component,size_t *out,lie_error *e) {
    if(!component || !component->info || !component->info->name || !out)
        return fail(e,LIE_INVALID,"Missing ModelOpt table component");
    size_t at=lie_weight_index_find(idx,component->info->name);
    const lie_weight_info *info=lie_weight_index_at(idx,at);
    lie_weight_source source;
    lie_status s=lie_weight_index_source(idx,at,&source,e);
    if(s!=LIE_OK)return s;
    if(info!=component->info || source.file!=component->tensor.file ||
       source.offset!=component->tensor.offset || source.bytes!=component->tensor.bytes)
        return fail(e,LIE_INVALID,"ModelOpt table component differs from catalogue");
    *out=at;return LIE_OK;
}
lie_status lie_qwen_ple_weights_open_modelopt(const lie_weight_index *idx,
    const lie_qwen_modelopt_ple_view *view,lie_qwen_ple_weights **out,lie_error *e) {
    if(!idx || !view || !view->ngram || !out || *out || !view->shards ||
       view->shards>4096 || !view->table || !view->rows ||
       view->kind>LIE_QWEN_PLE_NVFP4)
        return fail(e,LIE_INVALID,"Invalid ModelOpt mapped table binding");
    lie_qwen_ngram_info ni;
    lie_status s=lie_qwen_ngram_get_info(view->ngram,&ni,e);
    if(s!=LIE_OK)return s;
    if(ni.rows!=view->rows || !ni.head_dim || ni.head_dim%32)
        return fail(e,LIE_INVALID,"ModelOpt table differs from n-gram geometry");
    lie_qwen_ple_weights *w=calloc(1,sizeof(*w));
    if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt table binding");
    w->index=idx;w->ngram=view->ngram;w->shards=view->shards;w->table_only=1;
    w->head_dim=ni.head_dim;w->table_kind=(lie_qwen_ple_table_kind)view->kind;
    w->table_bits=view->kind==LIE_QWEN_PLE_AFFINE4?4:16;
    w->layout.table_rows=view->rows;
    w->table_scale=w->table_scale_2=SIZE_MAX;
    if(view->table_scale.info) {
        s=modelopt_component_index(idx,&view->table_scale,&w->table_scale,e);
        if(s!=LIE_OK)goto error;
    }
    if(view->table_scale_2.info) {
        s=modelopt_component_index(idx,&view->table_scale_2,&w->table_scale_2,e);
        if(s!=LIE_OK)goto error;
    }
    for(uint32_t k=0;k<3;++k) {
        s=modelopt_component_index(idx,&view->constant[k],w->constant+k,e);
        if(s!=LIE_OK)goto error;
    }
    uint64_t rows=0;
    for(uint32_t i=0;i<w->shards;++i) {
        const lie_weight_component *part=view->table+i;
        size_t at;
        s=modelopt_component_index(idx,part,&at,e);if(s!=LIE_OK)goto error;
        if(part->info->rank!=2 || !part->info->shape[0] ||
           part->info->shape[0]>UINT32_MAX ||
           rows>UINT64_MAX-part->info->shape[0]) {
            s=fail(e,LIE_INVALID,"Invalid ModelOpt table shard rows");goto error;
        }
        rows+=part->info->shape[0];w->ends[i]=rows;
        if(w->table_kind==LIE_QWEN_PLE_AFFINE4) {
            if(!view->scale || !view->bias) {
                s=fail(e,LIE_INVALID,"Missing ModelOpt affine table planes");goto error;
            }
            const char *name=part->info->name;
            size_t length=strlen(name);
            if(length<7 || strcmp(name+length-7,".weight")) {
                s=fail(e,LIE_INVALID,"Invalid ModelOpt affine table name");goto error;
            }
            char stem[LIE_WEIGHT_NAME_LIMIT+1];
            if(length-7>=sizeof(stem)) {s=fail(e,LIE_INVALID,"ModelOpt table name is too long");goto error;}
            memcpy(stem,name,length-7);stem[length-7]=0;
            s=lie_weight_index_affine4(idx,stem,&w->table[i],e);if(s!=LIE_OK)goto error;
            if(lie_affine4_rows(w->table[i])!=part->info->shape[0] ||
               lie_affine4_columns(w->table[i])!=w->head_dim) {
                s=fail(e,LIE_INVALID,"ModelOpt affine table geometry differs");goto error;
            }
            lie_weight_source planes[3];
            s=lie_affine4_sources(w->table[i],planes,e);if(s!=LIE_OK)goto error;
            const lie_weight_component *catalogue[3]={part,view->scale+i,view->bias+i};
            for(uint32_t k=0;k<3;++k) {
                size_t plane;
                s=modelopt_component_index(idx,catalogue[k],&plane,e);if(s!=LIE_OK)goto error;
                if(planes[k].file!=catalogue[k]->tensor.file ||
                   planes[k].offset!=catalogue[k]->tensor.offset ||
                   planes[k].bytes!=catalogue[k]->tensor.bytes) {
                    s=fail(e,LIE_INVALID,"ModelOpt affine plane differs from catalogue");goto error;
                }
            }
        } else {
            w->bf16_table[i]=at;
            lie_weight_dtype dtype=w->table_kind==LIE_QWEN_PLE_BF16?LIE_WEIGHT_BF16:
                w->table_kind==LIE_QWEN_PLE_FP8?LIE_WEIGHT_F8_E4M3:LIE_WEIGHT_U8;
            uint32_t width=w->table_kind==LIE_QWEN_PLE_NVFP4?w->head_dim/2:w->head_dim;
            if(part->info->dtype!=dtype || part->info->shape[1]!=width) {
                s=fail(e,LIE_INVALID,"ModelOpt table format differs from catalogue");goto error;
            }
            if(w->table_kind==LIE_QWEN_PLE_NVFP4) {
                if(!view->scale) {s=fail(e,LIE_INVALID,"Missing ModelOpt NVFP4 block scale");goto error;}
                s=modelopt_component_index(idx,view->scale+i,w->block_table+i,e);
                if(s!=LIE_OK)goto error;
                const lie_weight_info *scale=view->scale[i].info;
                if(scale->dtype!=LIE_WEIGHT_F8_E4M3 || scale->rank!=2 ||
                   scale->shape[0]!=part->info->shape[0] ||
                   scale->shape[1]!=w->head_dim/16 ||
                   view->scale[i].tensor.file!=part->tensor.file) {
                    s=fail(e,LIE_INVALID,"ModelOpt NVFP4 block scales differ");goto error;
                }
            }
        }
    }
    if(rows!=view->rows) {s=fail(e,LIE_INVALID,"ModelOpt table row count differs");goto error;}
    uint64_t width=w->table_kind==LIE_QWEN_PLE_AFFINE4?
        (uint64_t)w->head_dim/2+w->head_dim/8:
        w->table_kind==LIE_QWEN_PLE_BF16?(uint64_t)w->head_dim*2:
        w->table_kind==LIE_QWEN_PLE_FP8?w->head_dim:
        (uint64_t)w->head_dim/2+w->head_dim/16;
    if(width>UINT64_MAX/rows) {s=fail(e,LIE_RESOURCE_LIMIT,"ModelOpt table bytes overflow");goto error;}
    w->layout.table_bytes=rows*width;
    *out=w;return LIE_OK;
error:lie_qwen_ple_weights_close(&w);return s;
}
const lie_qwen_ngram *lie_qwen_ple_weights_ngram(const lie_qwen_ple_weights *w) { return w?w->ngram:NULL; }
uint32_t lie_qwen_ple_weights_table_bits(const lie_qwen_ple_weights *w) {return w?w->table_bits:0;}
lie_qwen_ple_table_kind lie_qwen_ple_weights_table_kind(const lie_qwen_ple_weights *w) {return w?w->table_kind:LIE_QWEN_PLE_AFFINE4;}
uint32_t lie_qwen_ple_weights_checked(const lie_qwen_ple_weights *w) {return w?w->checked:0;}
void lie_qwen_ple_weights_uncheck(lie_qwen_ple_weights *w) {if(w)w->checked=0;}
lie_status lie_qwen_ple_weights_sources(const lie_qwen_ple_weights *w,lie_qwen_ple_sources *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid PLE source view request");
    if(w->table_only)return fail(e,LIE_UNSUPPORTED,"ModelOpt binding supplies table rows only");
    lie_qwen_ple_sources v={.key=w->matrix[0],.value=w->matrix[1]};
    for(unsigned i=0;i<4;++i) {
        lie_status s=lie_weight_index_component(w->index,w->parameter[i],v.parameter+i,e);if(s!=LIE_OK)return s;
    }
    for(unsigned i=0;i<3;++i) {
        lie_status s=lie_weight_index_component(w->index,w->constant[i],v.constant+i,e);if(s!=LIE_OK)return s;
    }
    if(w->table_scale!=SIZE_MAX && w->table_kind<=LIE_QWEN_PLE_BF16) {
        lie_status s=lie_weight_index_component(w->index,w->table_scale,&v.table_scale,e);if(s!=LIE_OK)return s;
    }
    *out=v;return LIE_OK;
}
static float e4m3_value(uint8_t bits);
static lie_status read_scale_index(const lie_qwen_ple_weights *w,size_t index,float *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid PLE table scale destination");
    if(index==SIZE_MAX) {*out=1.f;return LIE_OK;}
    const lie_weight_info *p=lie_weight_index_at(w->index,index);
    unsigned char raw[8];lie_status s=lie_weight_index_read(w->index,index,0,raw,(size_t)p->bytes,e);if(s!=LIE_OK)return s;
    uint64_t bits=0;for(unsigned i=0;i<p->bytes;++i)bits|=(uint64_t)raw[i]<<(8*i);
    float v=0;
    switch(p->dtype) {
    case LIE_WEIGHT_F32:case LIE_WEIGHT_BF16: {
        uint32_t word=(uint32_t)bits;if(p->dtype==LIE_WEIGHT_BF16)word<<=16;memcpy(&v,&word,4);break;
    }
    case LIE_WEIGHT_F16: {
        unsigned exponent=(unsigned)(bits>>10)&31,mantissa=(unsigned)bits&1023;
        if(exponent==31)return fail(e,LIE_INVALID,"Nonfinite PLE table scale");
        v=exponent?ldexpf((float)(1024+mantissa),(int)exponent-25):ldexpf((float)mantissa,-24);
        if(bits&32768)v=-v;
        break;
    }
    case LIE_WEIGHT_F8_E4M3:v=e4m3_value((uint8_t)bits);break;
    case LIE_WEIGHT_F64: {double value;_Static_assert(sizeof(double)==8 && DBL_MANT_DIG==53,"IEEE binary64 required");memcpy(&value,&bits,8);v=(float)value;break;}
    case LIE_WEIGHT_I8:case LIE_WEIGHT_I16:case LIE_WEIGHT_I32:case LIE_WEIGHT_I64: {
        unsigned width=(unsigned)p->bytes*8;
        if(width<64 && (bits&(UINT64_C(1)<<(width-1))))bits|=UINT64_MAX<<width;
        int64_t value;memcpy(&value,&bits,8);v=(float)value;break;
    }
    case LIE_WEIGHT_BOOL:v=bits!=0;break;
    default:v=(float)bits;break;
    }
    if(!isfinite(v))return fail(e,LIE_INVALID,"Nonfinite PLE table scale");
    s=lie_weight_index_read(w->index,index,0,NULL,0,e);if(s!=LIE_OK)return s;
    *out=v;return LIE_OK;
}
lie_status lie_qwen_ple_weights_scale(const lie_qwen_ple_weights *w,float *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid PLE table scale destination");
    /* FP8/NVFP4 convert on HOST using their own internal scalar; open_table
     * never assigns table.weight_scale for those classes. GPU scale is one. */
    return read_scale_index(w,w->table_kind>=LIE_QWEN_PLE_FP8?SIZE_MAX:w->table_scale,out,e);
}
lie_status lie_qwen_ple_weights_layout(const lie_qwen_ple_weights *w,lie_qwen_ple_weight_layout *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid PLE layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_ple_weights_check(lie_qwen_ple_weights *w,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing PLE binding");
    w->checked=0;
    lie_qwen_ngram_info ni;lie_qwen_ngram_get_info(w->ngram,&ni,e);const uint64_t *expected[]={ni.multipliers,ni.offsets,ni.sizes};
    unsigned char raw[LIE_QWEN_NGRAM_HEADS*8];
    for(unsigned i=0;i<3;++i) {
        unsigned count=i?ni.heads:ni.n;lie_status s=lie_weight_index_read(w->index,w->constant[i],0,raw,count*8,e);if(s!=LIE_OK)return s;
        for(unsigned j=0;j<count;++j) { uint64_t value=0;for(unsigned k=0;k<8;++k)value|=(uint64_t)raw[j*8+k]<<(8*k);
            if(value!=expected[i][j])return fail(e,LIE_INVALID,"Shipped PLE hash constants differ from derived values"); }
    }
    for(unsigned i=0;i<3;++i) { lie_status s=lie_weight_index_read(w->index,w->constant[i],0,NULL,0,e);if(s!=LIE_OK)return s; }
    w->checked=1;return LIE_OK;
}
lie_status lie_qwen_ple_weights_matrix(const lie_qwen_ple_weights *w,unsigned value,void *out,size_t bytes,lie_error *e) {
    if (!w || value>1)return fail(e,LIE_INVALID,"Invalid PLE projection selection");
    if(w->table_only)return fail(e,LIE_UNSUPPORTED,"ModelOpt binding supplies table rows only");
    return lie_affine4_read_rows(w->matrix[value],0,lie_affine4_rows(w->matrix[value]),out,bytes,e);
}
lie_status lie_qwen_ple_weights_check_views(lie_qwen_ple_weights *w,const lie_qwen_ple_constant_views *views,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing PLE binding");
    w->checked=0;
    if(!views)return fail(e,LIE_INVALID,"Missing original PLE constant views");
    lie_qwen_ngram_info ni;lie_status s=lie_qwen_ngram_get_info(w->ngram,&ni,e);if(s!=LIE_OK)return s;
    const uint64_t *expected[]={ni.multipliers,ni.offsets,ni.sizes};
    for(unsigned i=0;i<3;++i) {
        uint32_t count=i?ni.heads:ni.n;size_t bytes=(size_t)count*8;
        if(!views->data[i] || views->bytes[i]!=bytes || bytes>UINTPTR_MAX-(uintptr_t)views->data[i])
            return fail(e,LIE_INVALID,"Invalid original PLE I64 constant extent");
    }
    for(unsigned i=0;i<3;++i) {
        uint32_t count=i?ni.heads:ni.n;const unsigned char *raw=views->data[i];
        for(uint32_t j=0;j<count;++j) {
            uint64_t value=0;for(unsigned k=0;k<8;++k)value|=(uint64_t)raw[(size_t)j*8+k]<<(k*8);
            if(value!=expected[i][j])return fail(e,LIE_INVALID,"Shipped PLE hash constants differ from derived values");
        }
    }
    for(unsigned i=0;i<3;++i) {s=lie_weight_index_read(w->index,w->constant[i],0,NULL,0,e);if(s!=LIE_OK)return s;}
    w->checked=1;return LIE_OK;
}
lie_status lie_qwen_ple_weights_parameters(const lie_qwen_ple_weights *w,lie_qwen_norm_mode mode,void *out,size_t bytes,lie_error *e) {
    if(w && w->table_only)return fail(e,LIE_UNSUPPORTED,"ModelOpt binding supplies table rows only");
    if(!w || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || w->layout.parameter_bytes>UINTPTR_MAX-(uintptr_t)out)return fail(e,LIE_INVALID,"Invalid PLE parameter destination or convention");
    if(bytes<w->layout.parameter_bytes)return fail(e,LIE_BUFFER_SMALL,"PLE parameter destination is too small");
    unsigned char raw[4096];
    for(unsigned i=0;i<4;++i) {
        uint64_t total=(uint64_t)w->wide*(i==3?w->taps:1)*2;
        for(uint64_t at=0;at<total;) {
            size_t n=(size_t)(total-at);if(n>sizeof(raw))n=sizeof(raw);
            lie_status s=lie_weight_index_read(w->index,w->parameter[i],at,raw,n,e);if(s!=LIE_OK)return s;
            for(size_t j=0;j<n;j+=2) {
                uint32_t bits=((uint32_t)raw[j]|((uint32_t)raw[j+1]<<8))<<16;float v;memcpy(&v,&bits,4);
                if(!isfinite(v))return fail(e,LIE_INVALID,"Nonfinite PLE normalization or convolution weight");
                if(i==3)memcpy((unsigned char*)out+w->layout.conv_offset+at+j,raw+j,2);
                else { if(mode==LIE_QWEN_NORM_DELTA)v=1.f+v;memcpy(&bits,&v,4);unsigned char *dst=(unsigned char*)out+(size_t)i*w->wide*4+(at+j)*2;for(unsigned k=0;k<4;++k)dst[k]=(unsigned char)(bits>>(k*8)); }
            }
            at+=n;
        }
    }
    for(unsigned i=0;i<4;++i) { lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,NULL,0,e);if(s!=LIE_OK)return s; }
    return LIE_OK;
}
static int overlaps(const void *a,size_t n,const void *b,size_t m) { uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && x<y+m && y<x+n; }
static lie_status table_raw(const lie_qwen_ple_weights *w,uint32_t count,lie_affine4_layout *out,lie_error *e) {
    if(w->table_bits==4)return lie_affine4_plan(count,w->head_dim,0,out,e);
    if(!out || !count || count>1048576)return fail(e,LIE_INVALID,"Invalid BF16 PLE row layout");
    size_t width=(size_t)w->head_dim*2;
    if(width>SIZE_MAX/count)return fail(e,LIE_RESOURCE_LIMIT,"BF16 PLE row bytes overflow");
    size_t bytes=(size_t)count*width;
    *out=(lie_affine4_layout){count,w->head_dim,count,bytes,bytes,bytes,bytes};return LIE_OK;
}
static void table_widths(const lie_qwen_ple_weights *w,size_t rb[3]) {
    switch(w->table_kind) {
    case LIE_QWEN_PLE_AFFINE4:rb[0]=w->head_dim/2;rb[1]=rb[2]=w->head_dim/16;break;
    case LIE_QWEN_PLE_BF16:rb[0]=(size_t)w->head_dim*2;rb[1]=rb[2]=0;break;
    case LIE_QWEN_PLE_FP8:rb[0]=w->head_dim;rb[1]=rb[2]=0;break;
    case LIE_QWEN_PLE_NVFP4:rb[0]=w->head_dim/2;rb[1]=w->head_dim/16;rb[2]=0;break;
    }
}
static uint32_t table_planes(const lie_qwen_ple_weights *w) {
    return w->table_kind==LIE_QWEN_PLE_AFFINE4?3:w->table_kind==LIE_QWEN_PLE_NVFP4?2:1;
}
lie_status lie_qwen_ple_weights_gather_layout(const lie_qwen_ple_weights *w,uint32_t count,lie_affine4_layout *l,size_t *scratch,lie_error *e) {
    if(!w || !scratch)return fail(e,LIE_INVALID,"Invalid PLE gather layout request");
    if(w->table_bits==16) {
        lie_status s=table_raw(w,count,l,e);if(s!=LIE_OK)return s;
        size_t rb[3];table_widths(w,rb);lie_row_gather_sizes p;
        s=lie_row_gather_plan(w->shards,w->shards,rb,count,1,&p,e);if(s!=LIE_OK)return s;
        size_t refs=(size_t)count*sizeof(lie_row_ref);
        size_t stage=w->table_kind>=LIE_QWEN_PLE_FP8?p.output_bytes:0;
        if(stage>SIZE_MAX-7)return fail(e,LIE_RESOURCE_LIMIT,"PLE gather staging overflows");
        stage=(stage+7)&~(size_t)7;
        if(stage>SIZE_MAX-refs || p.scratch_bytes>SIZE_MAX-refs-stage)return fail(e,LIE_RESOURCE_LIMIT,"PLE gather scratch overflows");
        *scratch=refs+stage+p.scratch_bytes;return LIE_OK;
    }
    size_t need;lie_status s=lie_affine4_gather_layout(count,w->head_dim,l,&need,e);if(s!=LIE_OK)return s;
    *scratch=need+(size_t)count*sizeof(lie_affine4_row);return LIE_OK;
}
lie_status lie_qwen_ple_weights_gather_with_io(const lie_qwen_ple_weights *w,const uint64_t *ids,uint32_t count,void *out,size_t bytes,
                                      void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    if(!w || !w->checked)return fail(e,LIE_INVALID,"PLE hash constants have not been verified");
    if(w->table_bits!=4)return fail(e,LIE_UNSUPPORTED,"BF16 PLE gathering requires the mapped host pipeline");
    lie_affine4_layout l;size_t need;lie_status s=lie_qwen_ple_weights_gather_layout(w,count,&l,&need,e);if(s!=LIE_OK)return s;
    size_t id_bytes=(size_t)count*8,map_bytes=(size_t)count*sizeof(lie_affine4_row);
    if(bytes<l.bytes || scratch_bytes<need)return fail(e,LIE_BUFFER_SMALL,"PLE gather storage is too small");
    if(!ids || (uintptr_t)ids%8 || id_bytes>UINTPTR_MAX-(uintptr_t)ids || !scratch || (uintptr_t)scratch%8 || need>UINTPTR_MAX-(uintptr_t)scratch ||
       !out || l.bytes>UINTPTR_MAX-(uintptr_t)out || (stats && ((uintptr_t)stats%_Alignof(lie_affine4_gather_stats) || sizeof(*stats)>UINTPTR_MAX-(uintptr_t)stats)))return fail(e,LIE_INVALID,"Invalid PLE gather spans");
    const void *ptrs[]={ids,out,scratch,stats};const size_t sizes[]={id_bytes,l.bytes,need,stats?sizeof(*stats):0};
    for(unsigned i=0;i<4;++i) {
        if(overlaps(ptrs[i],sizes[i],w,sizeof(*w)))return fail(e,LIE_INVALID,"PLE gather span overlaps binding");
        for(unsigned j=0;j<i;++j)if(overlaps(ptrs[i],sizes[i],ptrs[j],sizes[j]))return fail(e,LIE_INVALID,"PLE gather spans overlap");
    }
    for(unsigned i=0;i<count;++i)if(ids[i]>=w->layout.table_rows)return fail(e,LIE_INVALID,"PLE table row is out of range");
    lie_affine4_row *selection=scratch;
    for(unsigned i=0;i<count;++i) { unsigned lo=0,hi=w->shards;
        while(lo<hi) { unsigned mid=lo+(hi-lo)/2;if(ids[i]<w->ends[mid])hi=mid;else lo=mid+1; }
        selection[i]=(lie_affine4_row){lo,(uint32_t)(ids[i]-(lo?w->ends[lo-1]:0))};
    }
    return lie_affine4_gather_with_io((const lie_affine4 *const*)w->table,w->shards,selection,count,out,bytes,(unsigned char*)scratch+map_bytes,scratch_bytes-map_bytes,stats,io,e);
}
lie_status lie_qwen_ple_weights_gather(const lie_qwen_ple_weights *w,const uint64_t *ids,uint32_t count,void *out,size_t bytes,
                                      void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,lie_error *e) {
    return lie_qwen_ple_weights_gather_with_io(w,ids,count,out,bytes,scratch,scratch_bytes,stats,NULL,e);
}

/* HostTable.gather at the frozen recipe-applied TensorFold v0.6.1 path:
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026 TensorFold
 * contributors. See third_party/TensorFold-LICENSE. Generic mapping/row jobs
 * live in the shared C core; this adapter owns only PLE global-row binding. */
struct lie_qwen_ple_host {
    pthread_t owner;const lie_qwen_ple_weights *weights;
    uint32_t workers,groups,components_count;size_t metadata_bytes;uint64_t mapped_virtual_bytes;
    lie_row_source *sources;lie_weight_mapping **maps;lie_table_page_range *components;
    uint16_t fp8_lut[256];float nvfp4_global;
};
static lie_status host_groups(const lie_qwen_ple_weights *w,const lie_weight_file **files,uint32_t *groups,uint64_t *virtual_bytes,lie_error *e) {
    if(!w || !groups || !virtual_bytes)return fail(e,LIE_INVALID,"Missing mapped PLE binding");
    *groups=0;*virtual_bytes=0;
    if(w->table_bits==16) {
        /* Non-affine tables partition by shard ordinal, even in the same file.
         * Its _copy_rows partitions by shard ordinal, not file identity. */
        for(uint32_t i=0;i<w->shards;++i) {
            lie_weight_source source;lie_status r=lie_weight_index_source(w->index,w->bf16_table[i],&source,e);if(r!=LIE_OK)return r;
            lie_weight_mapping_source_sizes p;r=lie_weight_mapping_source_plan(&source,&p,e);if(r!=LIE_OK)return r;
            if(p.mapped_bytes>UINT64_MAX-*virtual_bytes)return fail(e,LIE_RESOURCE_LIMIT,"BF16 PLE virtual extent overflows");
            files[i]=source.file;*virtual_bytes+=p.mapped_bytes;++*groups;
            if(w->table_kind==LIE_QWEN_PLE_NVFP4) {
                r=lie_weight_index_source(w->index,w->block_table[i],&source,e);if(r!=LIE_OK)return r;
                if(source.file!=files[i])return fail(e,LIE_INVALID,"NVFP4 PLE code and block scale must share one shard file");
                r=lie_weight_mapping_source_plan(&source,&p,e);if(r!=LIE_OK)return r;
                if(p.mapped_bytes>UINT64_MAX-*virtual_bytes)return fail(e,LIE_RESOURCE_LIMIT,"NVFP4 PLE virtual extent overflows");
                *virtual_bytes+=p.mapped_bytes;
            }
        }
        return LIE_OK;
    }
    for(uint32_t i=0;i<w->shards;++i) {
        const lie_weight_file *f=lie_affine4_shared_file(w->table[i]);
        if(!f)return fail(e,LIE_INVALID,"Mapped PLE components must share one file per shard");
        uint32_t g=0;while(g<*groups && files[g]!=f)++g;
        if(g==*groups) {
            uint64_t bytes=lie_weight_mapping_extent(f);
            if(!bytes || UINT64_MAX-*virtual_bytes<bytes)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE virtual extent overflows");
            files[(*groups)++]=f;*virtual_bytes+=bytes;
        }
    }
    return LIE_OK;
}
static lie_status host_plan_known(const lie_qwen_ple_weights *w,uint32_t groups,uint32_t components,uint64_t virtual_bytes,uint32_t count,uint32_t workers,lie_qwen_ple_host_sizes *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid mapped PLE plan");
    size_t rb[3];table_widths(w,rb);lie_row_gather_sizes s;
    lie_status r=lie_row_gather_plan(w->shards,groups,rb,count,workers,&s,e);if(r!=LIE_OK)return r;
    lie_qwen_ple_host_sizes p={0};r=table_raw(w,count,&p.raw,e);if(r!=LIE_OK)return r;
    size_t refs=(size_t)count*sizeof(lie_row_ref);
    size_t raw_stage=w->table_kind>=LIE_QWEN_PLE_FP8?s.output_bytes:0;
    if(raw_stage>SIZE_MAX-7)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE staging overflows");
    raw_stage=(raw_stage+7)&~(size_t)7;
    if(raw_stage>SIZE_MAX-refs || s.scratch_bytes>SIZE_MAX-refs-raw_stage)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE scratch overflows");
    p.scratch_bytes=refs+raw_stage+s.scratch_bytes;
    p.own_host_bytes=sizeof(lie_qwen_ple_host)+(size_t)w->shards*sizeof(lie_row_source)+(size_t)groups*(sizeof(lie_weight_mapping*)+lie_weight_mapping_storage());
    size_t component_owner=sizeof(lie_table_page_range)+lie_weight_mapping_storage();
    if(components>(SIZE_MAX-p.own_host_bytes)/component_owner)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE component metadata overflows");
    p.own_host_bytes+=(size_t)components*component_owner;
    p.groups=groups;p.jobs_capacity=s.jobs_capacity;p.mapped_virtual_bytes=virtual_bytes;*out=p;return LIE_OK;
}
lie_status lie_qwen_ple_host_plan(const lie_qwen_ple_weights *w,uint32_t count,uint32_t workers,lie_qwen_ple_host_sizes *out,lie_error *e) {
    const lie_weight_file *files[4096];uint32_t groups;uint64_t virtual_bytes;
    lie_status r=host_groups(w,files,&groups,&virtual_bytes,e);if(r!=LIE_OK)return r;
    return host_plan_known(w,groups,w->table_kind==LIE_QWEN_PLE_NVFP4?w->shards:0,virtual_bytes,count,workers,out,e);
}
lie_status lie_qwen_ple_host_plan_native(const lie_qwen_ple_weights *w,uint32_t count,uint32_t workers,lie_qwen_ple_host_sizes *out,lie_error *e) {
    const lie_weight_file *files[4096];uint32_t groups;uint64_t virtual_bytes;
    lie_status r=host_groups(w,files,&groups,&virtual_bytes,e);if(r!=LIE_OK)return r;
    if(w->table_bits==16)return host_plan_known(w,groups,w->table_kind==LIE_QWEN_PLE_NVFP4?w->shards:0,virtual_bytes,count,workers,out,e);
    for(uint32_t i=0;i<w->shards;++i) {
        lie_weight_source sources[3];r=lie_affine4_sources(w->table[i],sources,e);if(r!=LIE_OK)return r;
        for(uint32_t k=0;k<3;++k) {
            lie_weight_mapping_source_sizes p;r=lie_weight_mapping_source_plan(sources+k,&p,e);if(r!=LIE_OK)return r;
            if(p.mapped_bytes>UINT64_MAX-virtual_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE component virtual extent overflows");
            virtual_bytes+=p.mapped_bytes;
        }
    }
    return host_plan_known(w,groups,w->shards*3,virtual_bytes,count,workers,out,e);
}
lie_status lie_qwen_ple_host_gather_layout(const lie_qwen_ple_host *h,uint32_t count,lie_qwen_ple_host_sizes *out,lie_error *e) {
    if(!h)return fail(e,LIE_INVALID,"Missing mapped PLE layout binding");
    return host_plan_known(h->weights,h->groups,h->components_count,h->mapped_virtual_bytes,count,h->workers,out,e);
}
lie_status lie_qwen_ple_host_page_plan(const lie_qwen_ple_weights *w,lie_table_page_sizes *out,uint32_t *ranges,lie_error *e) {
    if(!w || !out || !ranges || !w->shards)return fail(e,LIE_INVALID,"Missing PLE table page shape");
    lie_table_page_sizes s={0};
    for(uint32_t i=0;i<w->shards;++i) {
        uint64_t rows=w->ends[i]-(i?w->ends[i-1]:0);size_t rb[3];table_widths(w,rb);
        for(uint32_t k=0;k<table_planes(w);++k) {
            if(rows>SIZE_MAX/rb[k])return fail(e,LIE_RESOURCE_LIMIT,"PLE table page bytes overflow");
            lie_status r=lie_table_pages_shape_add(&s,(size_t)rows*rb[k],e);if(r!=LIE_OK)return r;
        }
    }
    lie_status r=lie_table_pages_shape_finish(&s,LIE_TABLE_PREFETCH_READERS,e);if(r!=LIE_OK)return r;
    *out=s;*ranges=w->shards*table_planes(w);return LIE_OK;
}
lie_status lie_qwen_ple_host_page_ranges(const lie_qwen_ple_host *h,lie_table_page_range *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    if(!h || !out || !count)return fail(e,LIE_INVALID,"Missing original table page range destination");
    uint32_t planes=table_planes(h->weights),n=h->weights->shards*planes;
    if(capacity<n)return fail(e,LIE_BUFFER_SMALL,"Original table page range destination is too small");
    size_t bytes=(size_t)n*sizeof(*out);
    if((uintptr_t)out%_Alignof(lie_table_page_range) || bytes>UINTPTR_MAX-(uintptr_t)out ||
       (uintptr_t)count%_Alignof(uint32_t) || sizeof(*count)>UINTPTR_MAX-(uintptr_t)count ||
       overlaps(out,bytes,count,sizeof(*count)) || overlaps(out,bytes,h,h->metadata_bytes) ||
       overlaps(count,sizeof(*count),h,h->metadata_bytes))
        return fail(e,LIE_INVALID,"Original table page range destination aliases metadata");
    for(uint32_t i=0;i<h->weights->shards;++i)for(uint32_t k=0;k<3;++k)
        if(overlaps(out,bytes,h->sources[i].planes[k],h->sources[i].plane_bytes[k]) ||
           overlaps(count,sizeof(*count),h->sources[i].planes[k],h->sources[i].plane_bytes[k]))
            return fail(e,LIE_INVALID,"Original table page range output overlaps mapped data");
    for(uint32_t i=0;i<h->components_count;++i) {
        const lie_table_page_range *s=h->components+i;
        if(!s->data || !s->bytes)return fail(e,LIE_INVALID,"Original component mapping creation is incomplete");
        if(overlaps(out,bytes,s->data,s->bytes) || overlaps(count,sizeof(*count),s->data,s->bytes))
            return fail(e,LIE_INVALID,"Original table page range output overlaps component mapping");
        lie_status r=lie_weight_mapping_span_check(s->mapping,s->data,s->bytes,e);if(r!=LIE_OK)return r;
    }
    for(uint32_t g=0;g<h->groups;++g) {
        lie_status r=lie_weight_mapping_check(h->maps[g],e);if(r!=LIE_OK)return r;
    }
    for(uint32_t k=0;k<planes;++k)for(uint32_t i=0;i<h->weights->shards;++i) {
        const lie_row_source *s=h->sources+i;
        out[k*h->weights->shards+i]=h->weights->table_kind==LIE_QWEN_PLE_NVFP4 && k==1?h->components[i]:
            h->weights->table_kind==LIE_QWEN_PLE_AFFINE4 && h->components_count?h->components[3*i+k]:
            (lie_table_page_range){h->maps[s->group],s->planes[k],s->plane_bytes[k]};
    }
    *count=n;return LIE_OK;
}
lie_status lie_qwen_ple_host_mapping_snapshot(const lie_qwen_ple_host *h,uint64_t *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing mapped PLE byte output");
    if(h && !pthread_equal(h->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Mapped PLE belongs to another creator");
    uint64_t bytes=0;
    if(h)for(uint32_t i=0;i<h->groups+h->components_count;++i) {
        const lie_weight_mapping *m=i<h->groups?h->maps[i]:h->components[i-h->groups].mapping;
        uint64_t extent=lie_weight_mapping_bytes(m);
        if(extent>UINT64_MAX-bytes)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE byte accounting overflows");
        bytes+=extent;
    }
    *out=bytes;return LIE_OK;
}
lie_status lie_qwen_ple_host_close(lie_qwen_ple_host **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing mapped PLE handle");
    lie_qwen_ple_host *h=*out;if(!h)return LIE_OK;
    if(!pthread_equal(h->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Mapped PLE belongs to another creator");
    for(uint32_t g=0;g<h->groups;++g)if(lie_weight_mapping_locked_views(h->maps[g]))
        return fail(e,LIE_INVALID,"Mapped PLE still has startup page locks");
    for(uint32_t i=0;i<h->components_count;++i)if(lie_weight_mapping_locked_views(h->components[i].mapping))
        return fail(e,LIE_INVALID,"Mapped PLE still has component page locks");
    for(uint32_t i=0;i<h->components_count;++i) {lie_status r=lie_weight_mapping_close(&h->components[i].mapping,e);if(r!=LIE_OK)return r;}
    for(uint32_t g=0;g<h->groups;++g) { lie_status r=lie_weight_mapping_close(&h->maps[g],e);if(r!=LIE_OK)return r; }
    free(h);*out=NULL;return LIE_OK;
}
static lie_status host_create(const lie_qwen_ple_weights *w,uint32_t workers,uint64_t budget,uint32_t native,lie_qwen_ple_host **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid mapped PLE destination");
    lie_qwen_ple_host_sizes p;lie_status r=native?lie_qwen_ple_host_plan_native(w,1,workers,&p,e):lie_qwen_ple_host_plan(w,1,workers,&p,e);if(r!=LIE_OK)return r;
    if(p.own_host_bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE exceeds metadata budget");
    uint32_t components=w->table_kind==LIE_QWEN_PLE_NVFP4?w->shards:native && w->table_bits==4?w->shards*3:0;
    size_t own=p.own_host_bytes-(size_t)(p.groups+components)*lie_weight_mapping_storage();
    lie_qwen_ple_host *h=calloc(1,own);if(!h)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate mapped PLE metadata");
    h->owner=pthread_self();h->weights=w;h->workers=workers;h->groups=p.groups;h->components_count=components;h->metadata_bytes=own;h->mapped_virtual_bytes=p.mapped_virtual_bytes;
    h->sources=(void*)(h+1);h->maps=(void*)(h->sources+w->shards);h->components=(void*)(h->maps+p.groups);*out=h;
    const lie_weight_file *files[4096];uint32_t groups;uint64_t virtual_bytes;
    r=host_groups(w,files,&groups,&virtual_bytes,e);if(r!=LIE_OK)return r;
    if(w->table_bits==16) {
        for(uint32_t i=0;i<w->shards;++i) {
            lie_weight_source source;r=lie_weight_index_source(w->index,w->bf16_table[i],&source,e);if(r!=LIE_OK)return r;
            r=lie_weight_mapping_open_source(&source,h->maps+i,e);if(r!=LIE_OK)return r;
            lie_row_source *rows=h->sources+i;
            rows->group=i;rows->rows=(uint32_t)(w->ends[i]-(i?w->ends[i-1]:0));rows->plane_bytes[0]=(size_t)source.bytes;
            r=lie_weight_mapping_source_view(h->maps[i],&source,&rows->planes[0],e);if(r!=LIE_OK)return r;
            if(w->table_kind==LIE_QWEN_PLE_NVFP4) {
                r=lie_weight_index_source(w->index,w->block_table[i],&source,e);if(r!=LIE_OK)return r;
                lie_table_page_range *c=h->components+i;c->bytes=(size_t)source.bytes;
                r=lie_weight_mapping_open_source(&source,&c->mapping,e);if(r!=LIE_OK)return r;
                r=lie_weight_mapping_source_view(c->mapping,&source,&c->data,e);if(r!=LIE_OK)return r;
                rows->planes[1]=c->data;rows->plane_bytes[1]=c->bytes;
            }
        }
        if(w->table_kind==LIE_QWEN_PLE_FP8) {
            float scale;r=read_scale_index(w,w->table_scale,&scale,e);if(r!=LIE_OK)return r;
            for(uint32_t i=0;i<256;++i) {
                float value=0;
                if((i&127)!=127) {
                    unsigned exponent=(i>>3)&15,mantissa=i&7;
                    value=exponent?ldexpf((float)(8+mantissa),(int)exponent-10):ldexpf((float)mantissa,-9);
                    if(i&128)value=-value;
                    value*=scale;
                }
                uint32_t bits;memcpy(&bits,&value,4);
                h->fp8_lut[i]=(i&127)==127?0x7fc0u:(uint16_t)((bits+0x7fffu+((bits>>16)&1u))>>16);
            }
        } else if(w->table_kind==LIE_QWEN_PLE_NVFP4) {
            r=read_scale_index(w,w->table_scale_2,&h->nvfp4_global,e);if(r!=LIE_OK)return r;
        }
        return LIE_OK;
    }
    if(!native)for(uint32_t g=0;g<groups;++g) {r=lie_weight_mapping_open(files[g],&h->maps[g],e);if(r!=LIE_OK)return r;}
    for(uint32_t i=0;i<w->shards;++i) {
        const lie_weight_file *f=lie_affine4_shared_file(w->table[i]);uint32_t g=0;while(g<groups && files[g]!=f)++g;
        if(g==groups)return fail(e,LIE_INVALID,"Mapped PLE file group disappeared");
        if(native) {
            lie_weight_source sources[3];r=lie_affine4_sources(w->table[i],sources,e);if(r!=LIE_OK)return r;
            for(uint32_t k=0;k<3;++k) {
                lie_table_page_range *c=h->components+3*i+k;c->bytes=(size_t)sources[k].bytes;
                r=lie_weight_mapping_open_source(sources+k,&c->mapping,e);if(r!=LIE_OK)return r;
                r=lie_weight_mapping_source_view(c->mapping,sources+k,&c->data,e);if(r!=LIE_OK)return r;
            }
            if(!h->maps[g]) {r=lie_weight_mapping_open_shared(files[g],&h->maps[g],e);if(r!=LIE_OK)return r;}
        }
        r=lie_affine4_mapped_rows(w->table[i],h->maps[g],g,&h->sources[i],e);if(r!=LIE_OK)return r;
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_host_create(const lie_qwen_ple_weights *w,uint32_t workers,uint64_t budget,lie_qwen_ple_host **out,lie_error *e) {
    return host_create(w,workers,budget,0,out,e);
}
lie_status lie_qwen_ple_host_create_native(const lie_qwen_ple_weights *w,uint32_t workers,uint64_t budget,lie_qwen_ple_host **out,lie_error *e) {
    return host_create(w,workers,budget,1,out,e);
}
/* host_table.py FP8Table/NVFP4Table: only the selected rows are converted.
 * The FP8 LUT rounds once after its table scale; NVFP4 rounds once after
 * E2M1 * per-16 E4M3 * global F32. Both publish little-endian BF16 words. */
static float e4m3_value(uint8_t bits) {
    if((bits&127)==127) {uint32_t nan=0x7fc00000u;float value;memcpy(&value,&nan,4);return value;}
    uint32_t exponent=(bits>>3)&15u,mantissa=bits&7u;
    float value=exponent?ldexpf((float)(8u+mantissa),(int)exponent-10):ldexpf((float)mantissa,-9);
    return bits&128u?-value:value;
}
static uint16_t rounded_bf16(float value) {
    uint32_t bits;memcpy(&bits,&value,4);
    return (uint16_t)((bits+0x7fffu+((bits>>16)&1u))>>16);
}
static void write_bf16(unsigned char *out,size_t at,uint16_t value) {
    out[2*at]=(unsigned char)value;out[2*at+1]=(unsigned char)(value>>8);
}
static void convert_ple_rows(const lie_qwen_ple_host *h,const unsigned char *raw,uint32_t count,unsigned char *out) {
    const lie_qwen_ple_weights *w=h->weights;
    size_t width=w->head_dim;
    if(w->table_kind==LIE_QWEN_PLE_FP8) {
        for(size_t i=0,n=(size_t)count*width;i<n;++i)write_bf16(out,i,h->fp8_lut[raw[i]]);
        return;
    }
    static const float e2m1[16]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    const unsigned char *blocks=raw+(size_t)count*width/2;
    for(size_t row=0;row<count;++row)for(size_t col=0;col<width;++col) {
        uint8_t code=raw[row*(width/2)+col/2],nibble=col&1?code>>4:code&15;
        float block=e4m3_value(blocks[row*(width/16)+col/16]);
        float value=e2m1[nibble]*block;
        value*=h->nvfp4_global;
        write_bf16(out,row*width+col,rounded_bf16(value));
    }
}
lie_status lie_qwen_ple_host_gather(const lie_qwen_ple_host *h,const uint64_t *ids,uint32_t count,void *out,size_t bytes,void *scratch,size_t scratch_bytes,
                                  lie_affine4_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    if(!h || !h->weights || !h->weights->checked)return fail(e,LIE_INVALID,"Mapped PLE hash constants have not been verified");
    const lie_qwen_ple_weights *w=h->weights;size_t rb[3];table_widths(w,rb);lie_row_gather_sizes p;
    lie_status r=lie_row_gather_plan(w->shards,h->groups,rb,count,h->workers,&p,e);if(r!=LIE_OK)return r;
    lie_affine4_layout output; r=table_raw(w,count,&output,e);if(r!=LIE_OK)return r;
    size_t refs=(size_t)count*sizeof(lie_row_ref),id_bytes=(size_t)count*8;
    size_t stage=w->table_kind>=LIE_QWEN_PLE_FP8?p.output_bytes:0;
    if(stage>SIZE_MAX-7)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE staging overflows");
    stage=(stage+7)&~(size_t)7;
    if(stage>SIZE_MAX-refs || p.scratch_bytes>SIZE_MAX-refs-stage)return fail(e,LIE_RESOURCE_LIMIT,"Mapped PLE scratch overflows");
    size_t need=refs+stage+p.scratch_bytes;
    if(bytes<output.bytes || scratch_bytes<need)return fail(e,LIE_BUFFER_SMALL,"Mapped PLE gather storage is too small");
    if(!ids || (uintptr_t)ids%8 || id_bytes>UINTPTR_MAX-(uintptr_t)ids || !scratch || (uintptr_t)scratch%8 || need>UINTPTR_MAX-(uintptr_t)scratch ||
       !out || output.bytes>UINTPTR_MAX-(uintptr_t)out || (stats && ((uintptr_t)stats%_Alignof(lie_affine4_gather_stats) || sizeof(*stats)>UINTPTR_MAX-(uintptr_t)stats)) ||
       (io && ((uintptr_t)io%_Alignof(lie_io_batch) || sizeof(*io)>UINTPTR_MAX-(uintptr_t)io || !io->run)))return fail(e,LIE_INVALID,"Invalid mapped PLE spans");
    const void *ptrs[]={ids,out,scratch,stats,io};size_t sizes[]={id_bytes,output.bytes,need,stats?sizeof(*stats):0,io?sizeof(*io):0};
    for(uint32_t i=0;i<5;++i) {
        if(overlaps(ptrs[i],sizes[i],h,h->metadata_bytes) || overlaps(ptrs[i],sizes[i],w,sizeof(*w)))return fail(e,LIE_INVALID,"Mapped PLE span overlaps metadata");
        for(uint32_t j=0;j<i;++j)if(overlaps(ptrs[i],sizes[i],ptrs[j],sizes[j]))return fail(e,LIE_INVALID,"Mapped PLE gather spans overlap");
        if(i)for(uint32_t s=0;s<w->shards;++s)for(uint32_t k=0;k<3;++k)if(overlaps(ptrs[i],sizes[i],h->sources[s].planes[k],h->sources[s].plane_bytes[k]))return fail(e,LIE_INVALID,"Mapped PLE output overlaps file rows");
        if(i)for(uint32_t s=0;s<h->components_count;++s)if(overlaps(ptrs[i],sizes[i],h->components[s].data,h->components[s].bytes))
            return fail(e,LIE_INVALID,"Mapped PLE output overlaps component pages");
    }
    for(uint32_t i=0;i<count;++i)if(ids[i]>=w->layout.table_rows)return fail(e,LIE_INVALID,"Mapped PLE row is out of range");
    for(uint32_t g=0;g<h->groups;++g) { r=lie_weight_mapping_check(h->maps[g],e);if(r!=LIE_OK)return r; }
    for(uint32_t i=0;i<h->components_count;++i) {r=lie_weight_mapping_check(h->components[i].mapping,e);if(r!=LIE_OK)return r;}
    lie_row_ref *selection=scratch;
    for(uint32_t i=0;i<count;++i) {
        uint32_t lo=0,hi=w->shards;
        while(lo<hi) { uint32_t mid=lo+(hi-lo)/2;if(ids[i]<w->ends[mid])hi=mid;else lo=mid+1; }
        selection[i]=(lie_row_ref){lo,(uint32_t)(ids[i]-(lo?w->ends[lo-1]:0))};
    }
    lie_row_gather_stats result={0};
    unsigned char *raw=stage?(unsigned char*)scratch+refs:out;
    r=lie_row_gather(h->sources,w->shards,h->groups,rb,selection,count,h->workers,raw,p.output_bytes,
                     (unsigned char*)scratch+refs+stage,scratch_bytes-refs-stage,&result,io,e);if(r!=LIE_OK)return r;
    for(uint32_t g=0;g<h->groups;++g) { r=lie_weight_mapping_check(h->maps[g],e);if(r!=LIE_OK)return r; }
    for(uint32_t i=0;i<h->components_count;++i) {r=lie_weight_mapping_check(h->components[i].mapping,e);if(r!=LIE_OK)return r;}
    if(stage)convert_ple_rows(h,raw,count,out);
    if(stats)*stats=(lie_affine4_gather_stats){count,0,result.jobs*table_planes(w),result.source_bytes,output.bytes};
    return LIE_OK;
}

/* SSDTable's model binding. Global row numbering follows shard insertion;
 * shared C17 row_read owns the unique/read/inverse byte algorithm. */
struct lie_qwen_ple_ssd {
    pthread_t owner;const lie_qwen_ple_weights *weights;uint32_t groups,ready;
    size_t metadata_bytes;lie_row_read_source *sources;lie_weight_source *files;int *fds;
};
static lie_status ssd_plan_known(const lie_qwen_ple_weights *w,uint32_t groups,uint32_t count,lie_qwen_ple_host_sizes *out,lie_error *e) {
    if(!w || !out || w->table_bits!=4)return fail(e,LIE_INVALID,"SSD PLE requires affine4 table rows");
    size_t widths[]={w->head_dim/2,w->head_dim/16,w->head_dim/16};lie_row_read_sizes s;
    lie_status r=lie_row_read_plan(w->shards,groups,widths,count,&s,e);if(r!=LIE_OK)return r;
    lie_qwen_ple_host_sizes p={0};r=lie_affine4_plan(count,w->head_dim,0,&p.raw,e);if(r!=LIE_OK)return r;
    size_t refs=(size_t)count*sizeof(lie_row_ref);
    if(s.scratch_bytes>SIZE_MAX-refs)return fail(e,LIE_RESOURCE_LIMIT,"SSD PLE scratch overflows");
    p.scratch_bytes=refs+s.scratch_bytes;
    p.own_host_bytes=sizeof(lie_qwen_ple_ssd)+(size_t)w->shards*sizeof(lie_row_read_source)+(size_t)groups*(sizeof(lie_weight_source)+sizeof(int));
    p.groups=groups;p.jobs_capacity=s.jobs_capacity;*out=p;return LIE_OK;
}
lie_status lie_qwen_ple_ssd_plan(const lie_qwen_ple_weights *w,uint32_t count,lie_qwen_ple_host_sizes *out,lie_error *e) {
    const lie_weight_file *files[4096];uint32_t groups;uint64_t ignored;
    lie_status r=host_groups(w,files,&groups,&ignored,e);if(r!=LIE_OK)return r;
    return ssd_plan_known(w,groups,count,out,e);
}
lie_status lie_qwen_ple_ssd_create(const lie_qwen_ple_weights *w,uint64_t budget,lie_qwen_ple_ssd **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid SSD PLE destination");
    const lie_weight_file *files[4096];uint32_t groups;uint64_t ignored;
    lie_status r=host_groups(w,files,&groups,&ignored,e);if(r!=LIE_OK)return r;
    lie_qwen_ple_host_sizes p;r=ssd_plan_known(w,groups,1,&p,e);if(r!=LIE_OK)return r;
    if(p.own_host_bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"SSD PLE metadata exceeds budget");
    lie_qwen_ple_ssd *s=calloc(1,p.own_host_bytes);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate SSD PLE metadata");
    s->owner=pthread_self();s->weights=w;s->groups=groups;s->metadata_bytes=p.own_host_bytes;
    s->sources=(lie_row_read_source *)(s+1);s->files=(lie_weight_source *)(s->sources+w->shards);s->fds=(int *)(s->files+groups);
    for(uint32_t g=0;g<groups;++g)s->fds[g]=-1;
    *out=s; /* Failed creation keeps all already opened descriptors reachable. */
    for(uint32_t i=0;i<w->shards;++i) {
        lie_weight_source components[3];r=lie_affine4_sources(w->table[i],components,e);if(r!=LIE_OK)return r;
        uint32_t g=0;while(g<groups && files[g]!=components[0].file)++g;
        if(g==groups)return fail(e,LIE_INVALID,"SSD PLE source group changed");
        if(s->fds[g]<0) {
            s->files[g]=(lie_weight_source){files[g],0,lie_weight_source_file_bytes(components)};
            r=lie_weight_source_open_random(s->files+g,s->fds+g,e);if(r!=LIE_OK)return r;
        }
        s->sources[i]=(lie_row_read_source){.group=g,.rows=lie_affine4_rows(w->table[i])};
        for(unsigned k=0;k<3;++k)s->sources[i].offsets[k]=components[k].offset;
    }
    s->ready=1;return LIE_OK;
}
lie_status lie_qwen_ple_ssd_gather_layout(const lie_qwen_ple_ssd *s,uint32_t count,lie_qwen_ple_host_sizes *out,lie_error *e) {
    if(!s || !s->ready)return fail(e,LIE_INVALID,"SSD PLE binding is incomplete");
    return ssd_plan_known(s->weights,s->groups,count,out,e);
}
static lie_status ssd_read(void *context,uint32_t group,uint64_t offset,void *out,size_t bytes,lie_error *e) {
    const lie_qwen_ple_ssd *s=context;
    if(group>=s->groups)return fail(e,LIE_INVALID,"SSD read group is outside binding");
    const lie_weight_source *source=s->files+group;
    if(offset>source->bytes || bytes>source->bytes-offset || (!out && bytes))
        return fail(e,LIE_INVALID,"SSD checkpoint read exceeds its source extent");
    uint64_t at=source->offset+offset;unsigned char *dst=out;
    while(bytes) {
        size_t count=bytes>(size_t)SSIZE_MAX?(size_t)SSIZE_MAX:bytes;
        if(at>(uint64_t)INT64_MAX || count>(uint64_t)INT64_MAX-at)
            return fail(e,LIE_INVALID,"SSD checkpoint read offset overflows");
        ssize_t n=pread(s->fds[group],dst,count,(off_t)at);
        if(n<0 && errno==EINTR)continue;
        if(n<=0)return fail(e,LIE_BACKEND_FAILED,n==0?"SSD checkpoint short read":"SSD checkpoint read failed");
        dst+=(size_t)n;bytes-=(size_t)n;at+=(uint64_t)n;
    }
    return LIE_OK;
}
lie_status lie_qwen_ple_ssd_gather(const lie_qwen_ple_ssd *s,const uint64_t *ids,uint32_t count,
    void *out,size_t bytes,void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    lie_qwen_ple_host_sizes p;lie_status r=lie_qwen_ple_ssd_gather_layout(s,count,&p,e);if(r!=LIE_OK)return r;
    const lie_qwen_ple_weights *w=s->weights;
    if(!w->checked)return fail(e,LIE_INVALID,"SSD PLE hash constants have not been verified");
    if(bytes<p.raw.bytes || scratch_bytes<p.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"SSD PLE gather storage is too small");
    if(!ids || (uintptr_t)ids%8 || (size_t)count*8>UINTPTR_MAX-(uintptr_t)ids || !out || p.raw.bytes>UINTPTR_MAX-(uintptr_t)out ||
       !scratch || (uintptr_t)scratch%8 || p.scratch_bytes>UINTPTR_MAX-(uintptr_t)scratch ||
       (stats && ((uintptr_t)stats%_Alignof(lie_affine4_gather_stats) || sizeof(*stats)>UINTPTR_MAX-(uintptr_t)stats)) ||
       (io && ((uintptr_t)io%_Alignof(lie_io_batch) || sizeof(*io)>UINTPTR_MAX-(uintptr_t)io || !io->run)))
        return fail(e,LIE_INVALID,"Invalid SSD PLE gather spans");
    const void *ptrs[]={ids,out,scratch,stats,io};size_t extents[]={(size_t)count*8,p.raw.bytes,p.scratch_bytes,stats?sizeof(*stats):0,io?sizeof(*io):0};
    for(unsigned i=0;i<5;++i) {
        if(overlaps(ptrs[i],extents[i],s,s->metadata_bytes) || overlaps(ptrs[i],extents[i],w,sizeof(*w)))return fail(e,LIE_INVALID,"SSD PLE span overlaps metadata");
        for(unsigned j=0;j<i;++j)if(overlaps(ptrs[i],extents[i],ptrs[j],extents[j]))return fail(e,LIE_INVALID,"SSD PLE spans overlap");
    }
    for(uint32_t i=0;i<count;++i)if(ids[i]>=w->layout.table_rows)return fail(e,LIE_INVALID,"SSD PLE row is outside table");
    /* The pinned native reader checks the batch around its parallel preads,
     * not once per run. Keep file identity checks at gather boundaries so the
     * up-to-64 workers spend their time on I/O rather than repeated fstat. */
    for(uint32_t g=0;g<s->groups;++g) {r=lie_weight_source_check(s->files+g,e);if(r!=LIE_OK)return r;}
    lie_row_ref *refs=scratch;
    for(uint32_t i=0;i<count;++i) {
        uint32_t lo=0,hi=w->shards;
        while(lo<hi) {uint32_t mid=lo+(hi-lo)/2;if(ids[i]<w->ends[mid])hi=mid;else lo=mid+1;}
        refs[i]=(lie_row_ref){lo,(uint32_t)(ids[i]-(lo?w->ends[lo-1]:0))};
    }
    size_t widths[]={w->head_dim/2,w->head_dim/16,w->head_dim/16},ref_bytes=(size_t)count*sizeof(*refs);
    lie_row_read_stats result;
    r=lie_row_read(s->sources,w->shards,s->groups,widths,refs,count,out,bytes,(char *)scratch+ref_bytes,scratch_bytes-ref_bytes,ssd_read,(void *)s,&result,io,e);
    if(r!=LIE_OK)return r;
    for(uint32_t g=0;g<s->groups;++g) {r=lie_weight_source_check(s->files+g,e);if(r!=LIE_OK)return r;}
    if(stats)*stats=(lie_affine4_gather_stats){result.rows,result.unique_rows,result.read_calls,result.source_bytes,result.staged_bytes};
    return LIE_OK;
}
lie_status lie_qwen_ple_ssd_close(lie_qwen_ple_ssd **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing SSD PLE handle");
    lie_qwen_ple_ssd *s=*out;if(!s)return LIE_OK;
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"SSD PLE belongs to another thread");
    s->ready=0;
    /* Linux close consumes the descriptor even on EINTR/EIO. Never retry an
     * already consumed numeric fd; other owned descriptors remain reachable. */
    for(uint32_t g=s->groups;g--;)if(s->fds[g]>=0) {int fd=s->fds[g];s->fds[g]=-1;if(close(fd))return fail(e,LIE_BACKEND_FAILED,"Cannot close SSD PLE descriptor");}
    free(s);*out=NULL;return LIE_OK;
}
