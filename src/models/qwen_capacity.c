/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold capacity.py/geometry.py at17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * Apache-2.0 and earlier MIT notices: third_party/tensorfold-v061-path.
 * Model-independent policy is in capacity.c; checked metadata is LIE-owned. */
#include "lie/qwen_capacity.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static int add(uint64_t *out,uint64_t n) {if(n>UINT64_MAX-*out)return 0;*out+=n;return 1;}
static int product(const uint64_t *v,size_t n,uint64_t *out) {
    uint64_t value=1;for(size_t i=0;i<n;++i) {if(v[i] && value>UINT64_MAX/v[i])return 0;value*=v[i];}*out=value;return 1;
}
#define SUM_PRODUCT(destination,...) do {const uint64_t factors_[]={__VA_ARGS__};uint64_t value_;\
    if(!product(factors_,sizeof(factors_)/sizeof(factors_[0]),&value_) || !add(&(destination),value_))goto overflow;} while(0)
static int ends(const char *s,const char *tail) {size_t n=strlen(s),m=strlen(tail);return n>=m && !memcmp(s+n-m,tail,m);}
static uint64_t dtype_bytes(lie_weight_dtype t) {
    switch(t) {
    case LIE_WEIGHT_BOOL:case LIE_WEIGHT_U8:case LIE_WEIGHT_I8:case LIE_WEIGHT_F8_E4M3:return 1;
    case LIE_WEIGHT_U16:case LIE_WEIGHT_I16:case LIE_WEIGHT_F16:case LIE_WEIGHT_BF16:return 2;
    case LIE_WEIGHT_U32:case LIE_WEIGHT_I32:case LIE_WEIGHT_F32:return 4;
    case LIE_WEIGHT_U64:case LIE_WEIGHT_I64:case LIE_WEIGHT_F64:return 8;
    }return 0;
}
static const char *group_key(const char *name,size_t *length) {
    for(const char *p=name;*p;++p) {
        size_t prefix=!strncmp(p,"layers.",7)?7:!strncmp(p,"blocks.",7)?7:0;if(!prefix)continue;
        const char *first=p+prefix,*end=first;while(*end>='0' && *end<='9')++end;
        if(end>first && *end=='.') {*length=(size_t)(end-first);return first;}
    }
    *length=strlen(name);return name;
}
typedef struct {const char *key;size_t length;uint64_t bytes;} weight_group;
static uint64_t hash(const char *s,size_t n) {uint64_t h=UINT64_C(14695981039346656037);for(size_t i=0;i<n;++i)h=(h^(unsigned char)s[i])*UINT64_C(1099511628211);return h;}
lie_status lie_qwen_capacity_weight_plan(const lie_qwen_model_weights *model,uint32_t mtp,lie_capacity_weights *out,lie_error *e) {
    return lie_qwen_capacity_weight_plan_storage(model,mtp,1,out,e);
}
static lie_status weight_plan_index(const lie_weight_index *index,uint32_t mtp,
    uint32_t mapped_tables,lie_capacity_weights *out,lie_error *e) {
    if(!index || !out || mtp>1 || mapped_tables>1)
        return fail(e,LIE_INVALID,"Invalid indexed capacity weight metadata");
    lie_weight_index_stats stats=lie_weight_index_get_stats(index);
    if(!stats.tensors || stats.tensors>LIE_WEIGHT_INDEX_TENSOR_LIMIT)return fail(e,LIE_INVALID,"Invalid capacity tensor catalogue size");
    size_t slots=1;while(slots<(size_t)stats.tensors*2)slots*=2;
    weight_group *groups=calloc(slots,sizeof(*groups));if(!groups)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate capacity grouping metadata");
    lie_capacity_weights w={0};uint64_t largest=0;lie_status r=LIE_OK;
    for(uint32_t i=0;i<stats.tensors;++i) {
        const lie_weight_info *t=lie_weight_index_at(index,i);
        if(!t || !t->name || t->rank>LIE_WEIGHT_RANK_LIMIT) {r=fail(e,LIE_INVALID,"Invalid capacity tensor header");goto done;}
        const char *name=t->name;
        if(strstr(name,"vision") || strstr(name,".visual.") || (!mtp && (!strncmp(name,"mtp.",4) || strstr(name,".mtp."))))continue;
        if(strstr(name,".ngram_embedding.shard_") || strstr(name,".ngram_embedding.shards.") || ends(name,".ngram_embedding.trellis")) {
            if(mapped_tables && !add(&w.mapped,t->bytes))goto overflow;
            continue;
        }
        uint64_t amount=dtype_bytes(t->dtype);if(!amount) {r=fail(e,LIE_INVALID,"Unknown capacity tensor dtype");goto done;}
        if(ends(name,".A_log") || ends(name,".dt_bias") || ends(name,".q_norm.weight") ||
           ends(name,".k_norm.weight") || ends(name,".hc_norm.weight"))amount=4;
        for(uint32_t d=0;d<t->rank;++d) {
            uint64_t n=t->shape[d];
            if((t->dtype==LIE_WEIGHT_U32 || t->dtype==LIE_WEIGHT_I32) && t->rank>=2 && d==t->rank-2) {
                if(n>UINT64_MAX-63)goto overflow;
                n=((n+63)/64)*64;
            }
            if(n && amount>UINT64_MAX/n)goto overflow;
            amount*=n;
        }
        if(mtp && strstr(name,"lm_head.")) {if(amount>UINT64_MAX/2)goto overflow;amount*=2;}
        if(!add(&w.resident,amount))goto overflow;
        if(amount>largest)largest=amount;
        if(!amount)continue;
        size_t length;const char *key=group_key(name,&length);size_t at=(size_t)hash(key,length)&(slots-1);
        while(groups[at].key && (groups[at].length!=length || memcmp(groups[at].key,key,length)))at=(at+1)&(slots-1);
        if(!groups[at].key) {groups[at].key=key;groups[at].length=length;}
        if(!add(&groups[at].bytes,amount))goto overflow;
    }
    for(size_t i=0;i<slots;++i)if(groups[i].bytes>largest)largest=groups[i].bytes;
    if(largest>UINT64_MAX/3)goto overflow;
    w.staging=3*largest;
    *out=w;
    goto done;
overflow:r=fail(e,LIE_RESOURCE_LIMIT,"Indexed capacity weight estimate overflows");
done:free(groups);return r;
}
lie_status lie_qwen_capacity_weight_plan_storage(const lie_qwen_model_weights *model,
    uint32_t mtp,uint32_t mapped_tables,lie_capacity_weights *out,lie_error *e) {
    return weight_plan_index(lie_qwen_model_weights_index(model),mtp,mapped_tables,out,e);
}
lie_status lie_qwen_capacity_modelopt_weight_plan_storage(const lie_qwen_modelopt_text_weights *model,
    uint32_t mapped_tables,lie_capacity_weights *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(model);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT)
        return fail(e,LIE_INVALID,"ModelOpt capacity needs a text catalogue");
    return weight_plan_index(lie_qwen_modelopt_text_weights_index(model),0,mapped_tables,out,e);
}
lie_status lie_qwen_capacity_modelopt_weight_plan(const lie_qwen_modelopt_text_weights *model,
    lie_capacity_weights *out,lie_error *e) {
    return lie_qwen_capacity_modelopt_weight_plan_storage(model,1,out,e);
}
static lie_status modelopt_fp8_face_extra(const lie_qwen_dense_face *face,
    uint64_t *resident,uint32_t *largest_k,lie_error *e) {
    if(!face || !face->parts || face->parts>LIE_QWEN_DENSE_FACE_PART_LIMIT ||
       !face->rows || !face->columns)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 capacity face");
    uint32_t mx=0,block=0;
    for(uint32_t i=0;i<face->parts;++i) {
        mx|=face->part[i].kind==LIE_QWEN_DENSE_MXFP8;
        block|=face->part[i].kind==LIE_QWEN_DENSE_FP8_BLOCK;
    }
    if(mx && block)return fail(e,LIE_INVALID,"ModelOpt FP8 capacity face mixes MXFP8 and block-FP8");
    uint32_t runs=block?face->runs:1;
    if(!runs || runs>LIE_QWEN_DENSE_FACE_PART_LIMIT)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 capacity run count");
    for(uint32_t i=0;i<runs;++i) {
        uint32_t kind=block?face->run[i].kind:
            mx?LIE_QWEN_DENSE_MXFP8:LIE_QWEN_DENSE_PLAIN;
        if(kind==LIE_QWEN_DENSE_PLAIN)continue;
        if(kind!=LIE_QWEN_DENSE_MXFP8 && kind!=LIE_QWEN_DENSE_FP8_BLOCK)
            return fail(e,LIE_INVALID,"Unknown ModelOpt FP8 capacity run kind");
        uint64_t rows=block?face->run[i].rows:face->rows;
        uint64_t padded=(rows+127u)/128u*128u;
        uint64_t groups=face->columns/(kind==LIE_QWEN_DENSE_MXFP8?32u:64u);
        if(!rows || face->columns%64 || padded>UINT64_MAX/groups/2 ||
           *resident>UINT64_MAX-padded*groups*2)
            return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 group scales exceed capacity range");
        *resident+=padded*groups*2;
        if(face->columns>*largest_k)*largest_k=face->columns;
    }
    return LIE_OK;
}
lie_status lie_qwen_capacity_modelopt_fp8_extra(const lie_qwen_modelopt_text_weights *model,
    uint32_t prefill_rows,uint32_t decode_rows,
    uint64_t *resident_bytes,uint64_t *scratch_bytes,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(model);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !prefill_rows || !decode_rows ||
       !resident_bytes || !scratch_bytes)
        return fail(e,LIE_INVALID,"Invalid ModelOpt FP8 capacity request");
    uint64_t resident=0;uint32_t largest_k=0;
    for(uint32_t i=0;i<cfg->layers;++i) {
        const lie_qwen_modelopt_layer_view *layer=lie_qwen_modelopt_text_weights_layer(model,i);
        if(!layer)return fail(e,LIE_INVALID,"Missing ModelOpt FP8 capacity layer");
        lie_status s=modelopt_fp8_face_extra(&layer->branch.input,&resident,&largest_k,e);
        if(s!=LIE_OK)return s;
        s=modelopt_fp8_face_extra(&layer->branch.output,&resident,&largest_k,e);
        if(s!=LIE_OK)return s;
        lie_qwen_modelopt_moe_view moe;
        s=lie_qwen_modelopt_moe_weights_view(layer->moe,&moe,e);if(s!=LIE_OK)return s;
        if(moe.shared_fp8_route) {
            s=modelopt_fp8_face_extra(&moe.shared_gate_up,&resident,&largest_k,e);
            if(s!=LIE_OK)return s;
            s=modelopt_fp8_face_extra(&moe.shared_down,&resident,&largest_k,e);
            if(s!=LIE_OK)return s;
        }
    }
    if(!largest_k) {
        *resident_bytes=resident;*scratch_bytes=0;return LIE_OK;
    }
    uint64_t rows=(uint64_t)prefill_rows+decode_rows;
    if(rows>(UINT64_MAX-8192u)/(largest_k+4ull))
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 prompt scratch exceeds capacity range");
    uint64_t scratch=rows*(largest_k+4ull)+8192u;
    if(scratch>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt FP8 prompt scratch exceeds capacity range");
    *resident_bytes=resident;*scratch_bytes=scratch;return LIE_OK;
}
lie_status lie_qwen_capacity_geometry_plan(const lie_qwen_mlx_config *c,const lie_qwen_capacity_options *o,
    lie_qwen_capacity_geometry *out,lie_error *e) {
    if(!c || !o || !out || !o->streams || o->streams>256 || o->depth>15 || !o->prefill_rows || o->prefill_rows>65535 ||
       (o->kv_bits!=4 && o->kv_bits!=8 && o->kv_bits!=16) || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS ||
       !c->hidden || !c->heads || !c->kv_heads || !c->head_dim || !c->key_heads || !c->value_heads || !c->key_dim || !c->value_dim ||
       !c->conv_kernel || !c->hc_streams || !c->index_dim || !c->index_ratio || !c->index_budget || !c->ple_kernel ||
       (o->kv_bits!=16 && c->head_dim%32))return fail(e,LIE_INVALID,"Invalid indexed capacity geometry");
    uint64_t linear=0,attention=0;
    for(uint32_t i=0;i<c->layers;++i) {if(c->layer_types[i]==LIE_QWEN_LINEAR)++linear;else if(c->layer_types[i]==LIE_QWEN_ATTENTION)++attention;else return fail(e,LIE_INVALID,"Unknown capacity layer kind");}
    uint64_t d=c->hidden,h=c->heads,hk=c->kv_heads,hd=c->head_dim,nk=c->key_heads,nv=c->value_heads,dk=c->key_dim,dv=c->value_dim;
    uint64_t hc=c->hc_streams,slots=(uint64_t)c->top_k+1,moe=c->moe_width,mtp=o->depth!=0,rows=o->streams==1?64:(uint64_t)o->streams*(o->depth+1);
    uint64_t q=0,v=0,width=0,extent=0,rowbytes=0,ple=c->ple_dim?c->ple_dim:d;
    SUM_PRODUCT(q,nk,dk);SUM_PRODUCT(v,nv,dv);SUM_PRODUCT(width,2,q);SUM_PRODUCT(width,2,v);SUM_PRODUCT(width,2,nv);
    SUM_PRODUCT(extent,d,hc);SUM_PRODUCT(extent,c->vocab);SUM_PRODUCT(extent,slots,moe+d);SUM_PRODUCT(extent,width);SUM_PRODUCT(extent,h,hd);
    SUM_PRODUCT(rowbytes,21,hc,d);SUM_PRODUCT(rowbytes,24,d);SUM_PRODUCT(rowbytes,4,ple);SUM_PRODUCT(rowbytes,12,h,hd);
    SUM_PRODUCT(rowbytes,4,hk,hd);SUM_PRODUCT(rowbytes,6,c->index_heads,c->index_dim);SUM_PRODUCT(rowbytes,4,c->experts);
    SUM_PRODUCT(rowbytes,slots,2*moe+2*d+24+c->experts/256);SUM_PRODUCT(rowbytes,2,width);SUM_PRODUCT(rowbytes,3,v);
    SUM_PRODUCT(rowbytes,8,c->hc_lowrank);SUM_PRODUCT(rowbytes,12,hc);SUM_PRODUCT(rowbytes,64);
    lie_qwen_capacity_geometry g={.prefill_row_bytes=rowbytes,.streams=o->streams,.reserve=o->depth+1,.ratio=c->index_ratio,
        .budget=c->index_budget,.first=256};
    uint64_t convwidth=0,replay=0,count=attention+mtp;
    SUM_PRODUCT(convwidth,2,q);SUM_PRODUCT(convwidth,v);
    SUM_PRODUCT(replay,4,q);SUM_PRODUCT(replay,4,v);SUM_PRODUCT(replay,8,nv);
    if(o->streams==1) {
        const uint64_t kept=5;
        SUM_PRODUCT(g.fixed_bytes,linear,4+kept,nv,dk,dv,4);
        SUM_PRODUCT(g.fixed_bytes,linear,2+kept,c->conv_kernel-1,convwidth,2);
        uint64_t perrow=replay;SUM_PRODUCT(perrow,2,width);SUM_PRODUCT(g.fixed_bytes,linear,rows,perrow);
        SUM_PRODUCT(g.fixed_bytes,16,rows,extent,4);SUM_PRODUCT(g.fixed_bytes,1+mtp,32,rows,2560,4);
        SUM_PRODUCT(g.fixed_bytes,2+kept,c->ple_kernel-1,c->ngram_size,hc,d,2);
        SUM_PRODUCT(g.fixed_bytes,mtp,kept,hc,d,2);
        SUM_PRODUCT(g.kv_per_slot,4,count,hk,o->kv_bits==16?hd*2:hd*o->kv_bits/8+hd/32*2);
        SUM_PRODUCT(g.index_per_slot,2,count,c->index_dim,2);
    } else {
        uint64_t rec=0,conv=0,tail=0,saved=0,live=0;
        SUM_PRODUCT(rec,linear,nv,dk,dv,4);SUM_PRODUCT(conv,linear,c->conv_kernel-1,convwidth,2);
        SUM_PRODUCT(tail,c->ple_kernel-1,c->ngram_size,hc,d,2);
        SUM_PRODUCT(live,2,rec);SUM_PRODUCT(live,conv);SUM_PRODUCT(live,tail);SUM_PRODUCT(live,linear,o->depth+1,replay);
        SUM_PRODUCT(g.fixed_bytes,o->streams,live);
        SUM_PRODUCT(saved,rec);SUM_PRODUCT(saved,conv);SUM_PRODUCT(saved,tail);SUM_PRODUCT(saved,mtp,hc,d,2);
        SUM_PRODUCT(g.fixed_bytes,8+(uint64_t)o->streams,saved);
        SUM_PRODUCT(g.fixed_bytes,1+mtp,linear,rows,width,2);
        SUM_PRODUCT(g.fixed_bytes,1+mtp,32,rows>4?rows:4,2560,4);
        SUM_PRODUCT(g.fixed_bytes,16,rows>64?rows:64,extent,4);
        SUM_PRODUCT(g.kv_per_slot,2,count,hk,o->kv_bits==16?hd*2:hd*o->kv_bits/8+hd/32*2);
        SUM_PRODUCT(g.index_per_slot,count,c->index_dim,2);
        g.scratch_extra=(uint64_t)c->index_budget+c->index_ratio;
    }
    SUM_PRODUCT(g.fixed_bytes,o->prefill_rows,rowbytes);
    SUM_PRODUCT(g.scratch_multiplier,(1+mtp)*rows+256,4);
    SUM_PRODUCT(g.scratch_heads,h,hd+2);
    *out=g;return LIE_OK;
overflow:return fail(e,LIE_RESOURCE_LIMIT,"Indexed capacity geometry estimate overflows");
}
lie_status lie_qwen_capacity_bytes_at(const void *context,uint64_t capacity,uint64_t *out,lie_error *e) {
    const lie_qwen_capacity_geometry *g=context;
    if(!g || !out || !g->streams || !g->ratio || !g->budget || capacity>UINT32_MAX)
        return fail(e,LIE_INVALID,"Invalid indexed capacity evaluation");
    uint64_t bytes=g->fixed_bytes,blocks=(capacity+g->ratio-1)/g->ratio,limit=(uint64_t)g->budget+g->ratio-1;
    uint64_t chunks=((capacity<limit?capacity:limit)+511)/512,scratch=blocks;
    SUM_PRODUCT(bytes,g->kv_per_slot,capacity);SUM_PRODUCT(bytes,g->index_per_slot,capacity+blocks);
    if(g->streams>1) {
        uint64_t first=capacity<g->first?capacity:g->first,smallblocks=(first+g->ratio-1)/g->ratio;
        SUM_PRODUCT(bytes,g->streams-1,g->kv_per_slot,first);SUM_PRODUCT(bytes,g->streams-1,g->index_per_slot,first+smallblocks);
    }
    SUM_PRODUCT(scratch,g->scratch_heads,chunks);SUM_PRODUCT(scratch,g->scratch_extra);SUM_PRODUCT(bytes,g->scratch_multiplier,scratch);
    *out=bytes;return LIE_OK;
overflow:return fail(e,LIE_RESOURCE_LIMIT,"Indexed capacity cache/workspace estimate overflows");
}
#undef SUM_PRODUCT
static int whitespace(unsigned char c) {return c==' ' || c=='\t' || c=='\n' || c=='\r' || c=='\v' || c=='\f';}
lie_status lie_qwen_capacity_prefill_rows_parse(const char *value,uint32_t *rows,uint32_t *explicit_rows,lie_error *e) {
    if(!rows || !explicit_rows || rows==explicit_rows)return fail(e,LIE_INVALID,"Invalid prefill row destinations");
    const unsigned char *p=(const unsigned char *)(value?value:"");while(whitespace(*p))++p;
    if(!*p) {*rows=2048;*explicit_rows=0;return LIE_OK;}
    uint32_t n=0,digits=0;
    while(*p>='0' && *p<='9') {
        uint32_t digit=*p++-'0';digits=1;
        if(n>16384/10 || (n==16384/10 && digit>16384%10))
            return fail(e,LIE_INVALID,"TENSORFOLD_PREFILL_ROWS requires 256 to 16384 ASCII decimal rows");
        n=n*10+digit;
    }
    while(whitespace(*p))++p;
    if(*p || !digits || n<256)return fail(e,LIE_INVALID,"TENSORFOLD_PREFILL_ROWS requires 256 to 16384 ASCII decimal rows");
    *rows=n;*explicit_rows=1;return LIE_OK;
}
/* Original families/qwen4_exp/cuda/prompt_plan.py choose at the recorded pin.
 * Header-validated affine mode is passed explicitly, without upstream types. */
lie_status lie_qwen_capacity_prompt_choose(const lie_qwen_mlx_config *c,const lie_qwen_capacity_geometry *g,
    const lie_qwen_capacity_prompt_options *o,const lie_capacity_receipt *receipt,lie_qwen_capacity_prompt_choice *out,lie_error *e) {
    if(!c || !g || !o || !receipt || !out || !o->world || o->world>256 || o->vision>1 || o->fp8>1 || o->affine>1 ||
       !g->prefill_row_bytes || !receipt->context_window)
        return fail(e,LIE_INVALID,"Invalid original idle prompt capacity metadata");
    lie_qwen_capacity_prompt_choice choice={.prefill_rows=2048,.receipt=*receipt};
    if(o->capability_major!=12 || o->capability_minor!=1 || o->world!=1 || o->vision || o->fp8 ||
       c->hidden!=2560 || c->experts!=512 || c->top_k!=10 || c->moe_width!=640 || c->hc_streams!=4 || c->hc_lowrank!=320 ||
       c->bits!=4 || c->group_size!=32 || !o->affine) {*out=choice;return LIE_OK;}
    uint64_t extra,workspace;
    if(!product((const uint64_t[]){2048,g->prefill_row_bytes},2,&extra) ||
       !product((const uint64_t[]){4096,g->prefill_row_bytes},2,&workspace) ||
       extra>UINT64_MAX-receipt->serving_peak_bytes_estimate)
        return fail(e,LIE_RESOURCE_LIMIT,"Original idle prompt workspace estimate overflows");
    uint64_t serving=receipt->serving_peak_bytes_estimate+extra;
    uint64_t total=receipt->startup_peak_bytes_estimate>serving?receipt->startup_peak_bytes_estimate:serving;
    if(total>receipt->budget_bytes) {*out=choice;return LIE_OK;}
    if(extra>UINT64_MAX-receipt->cache_workspace_bytes_estimate || receipt->mapped_table_bytes>UINT64_MAX-total)
        return fail(e,LIE_RESOURCE_LIMIT,"Original idle prompt receipt estimate overflows");
    choice.prefill_rows=4096;choice.expanded=1;choice.workspace_bytes=workspace;
    choice.receipt.cache_workspace_bytes_estimate+=extra;choice.receipt.serving_peak_bytes_estimate=serving;
    choice.receipt.total_bytes_estimate=total;choice.receipt.full_mapped_working_set_bytes_estimate=total+receipt->mapped_table_bytes;
    *out=choice;return LIE_OK;
}
