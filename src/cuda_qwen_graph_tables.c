/* SPDX-License-Identifier: MIT */
/* Model/cache loan mapping only. Shared C17 packing owns the table algorithm;
 * this adapter performs no device read, numerical CPU forward or CUDA call. */
#include "cuda_qwen_graph_internal.h"
#include <stdio.h>
#include <string.h>

static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static lie_status plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,
    uint32_t storage,lie_qwen_graph_table_sizes *out,lie_error *e) {
    if(!c || !o || !out || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS || !o->max_rows || o->max_rows>65535)
        return bad(e,"Invalid Qwen attention table plan");
    uint32_t layers=0;
    for(unsigned i=0;i<c->layers;++i)if(c->layer_types[i]==LIE_QWEN_ATTENTION)++layers;
    if(!layers) { *out=(lie_qwen_graph_table_sizes){0};return LIE_OK; }
    lie_row_pointer_loan loans[LIE_QWEN_MLX_LAYERS*6]={{0}};
    lie_row_tables_segment segment={.rows=o->max_rows,.pointers={loans,(uint64_t)layers*6*sizeof(*loans)}};
    lie_row_tables_args a={1,sizeof(a),1,layers,6,0,16,{&segment,sizeof(segment)}};
    lie_row_tables_info z;lie_status st=lie_row_tables_layout(&a,&z,e);if(st!=LIE_OK)return st;
    uint64_t ints=z.i32_bytes+(storage?4:0),offset=(ints+15)&~UINT64_C(15),bytes=offset+z.i64_bytes;
    *out=(lie_qwen_graph_table_sizes){layers,ints,z.i64_bytes,offset,bytes,bytes};return LIE_OK;
}
lie_status lie_qwen_graph_tables_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,lie_qwen_graph_table_sizes *out,lie_error *e) { return plan(c,o,0,out,e); }
lie_status lie_qwen_graph_tables_storage_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,lie_qwen_graph_table_sizes *out,lie_error *e) { return plan(c,o,1,out,e); }
static int cache(lie_cuda_span p,uint64_t n) {
    uintptr_t at=(uintptr_t)p.data;
    return n?at && !(at%16) && p.bytes==n && n<=UINTPTR_MAX-at:!at && !p.bytes;
}
static lie_status prepare(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,uint32_t capacity,uint32_t storage,
    const lie_cuda_qwen_state_view *view,uint32_t position,uint32_t rows,const lie_qwen_graph_table_sizes *sizes,
    void *pinned,lie_cuda_span device_ints,lie_cuda_span device_pointers,lie_qwen_graph_tables *t,lie_error *e) {
    if(!c || !o || !view || !sizes || !t || !sizes->layers || !pinned || !view->layers || view->rows!=rows ||
       !rows || rows>o->max_rows || !capacity || capacity>o->capacity || position>capacity || rows>capacity-position)
        return bad(e,"Invalid current Qwen attention table loans");
    lie_cuda_attn_prep_args prep={.abi_version=1,.struct_bytes=sizeof(prep),.rows=rows,.capacity=capacity,
        .context=capacity,.bits=o->kv_bits,.epsilon=(float)c->rms_epsilon};
    lie_cuda_attn_prep_sizes ps;lie_status st=lie_cuda_attn_prep_layout(&prep,&ps,e);if(st!=LIE_OK)return st;
    lie_cuda_qsa_score_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=rows,.capacity=capacity,
        .context=capacity,.budget=c->index_budget,.epsilon=(float)c->rms_epsilon};
    lie_cuda_qsa_score_sizes qs;st=lie_cuda_qsa_score_layout(&q,&qs,e);if(st!=LIE_OK)return st;
    const uint64_t used[]={ps.k,ps.v,ps.k_scales,ps.v_scales,ps.index_keys,qs.pooled};
    unsigned ordinal=0;
    for(unsigned i=0;i<c->layers;++i)if(c->layer_types[i]==LIE_QWEN_ATTENTION) {
        if(ordinal>=sizes->layers)return bad(e,"Qwen attention table layer count changed");
        const lie_cuda_qwen_layer_state *s=&view->layers[i];
        const lie_cuda_span p[]={s->k,s->v,s->k_scales,s->v_scales,s->index_keys,s->pooled};
        for(unsigned f=0;f<6;++f) {
            if(!cache(p[f],used[f]))return bad(e,"Qwen attention cache loan differs from its exact used extent");
            t->loans[ordinal*6+f]=(lie_row_pointer_loan){(uintptr_t)p[f].data,p[f].bytes};
        }
        ++ordinal;
    }
    if(ordinal!=sizes->layers)return bad(e,"Qwen attention table layer count changed");
    t->segment=(lie_row_tables_segment){position,rows,{t->loans,(uint64_t)ordinal*6*sizeof(*t->loans)},{0}};
    t->positions[0]=view->position;
    uintptr_t at=(uintptr_t)view->position.data;
    if(!at || at%4 || view->position.bytes<4 || at>UINTPTR_MAX-4)
        return bad(e,"Invalid Qwen attention position loan");
    lie_row_tables_args a={1,sizeof(a),1,ordinal,6,0,16,{&t->segment,sizeof(t->segment)}};
    lie_row_tables_info z;
    st=lie_row_tables_pack(&a,(lie_row_tables_span){pinned,sizes->ints_bytes},
        (lie_row_tables_span){(char*)pinned+sizes->pointers_offset,sizes->pointers_bytes},(lie_row_tables_span){0},&z,e);
    if(st!=LIE_OK)return st;
    uint64_t upload=z.i32_bytes+(storage?4:0);
    if(upload>sizes->ints_bytes || upload>device_ints.bytes || z.i64_bytes>device_pointers.bytes ||
       !device_ints.data || (uintptr_t)device_ints.data%4 || !device_pointers.data || (uintptr_t)device_pointers.data%8)
        return bad(e,"Invalid Qwen attention DEVICE table storage");
    if(storage) {
        t->capacities[0]=capacity;
        memcpy((char*)pinned+z.i32_bytes,&capacity,4);
    }
    ordinal=0;
    for(unsigned i=0;i<c->layers;++i)if(c->layer_types[i]==LIE_QWEN_ATTENTION) {
        t->bindings[i]=(lie_cuda_attn_multi_binding){.abi_version=1,.struct_bytes=sizeof(t->bindings[i]),.layer=ordinal++,
            .tables=a,.device_ints={device_ints.data,z.i32_bytes},.device_pointers={device_pointers.data,z.i64_bytes},
            .positions={t->positions,sizeof(t->positions)}};
        if(storage)t->storage_bindings[i]=(lie_cuda_attn_multi_storage_binding){.abi_version=1,.struct_bytes=sizeof(t->storage_bindings[i]),
            .binding=&t->bindings[i],.capacities={t->capacities,sizeof(t->capacities)},
            .device_capacities={(char*)device_ints.data+z.i32_bytes,4}};
    }
    t->info=z;return LIE_OK;
}
lie_status lie_qwen_graph_tables_prepare(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,
    const lie_cuda_qwen_state_view *v,uint32_t position,uint32_t rows,const lie_qwen_graph_table_sizes *sizes,
    void *pinned,lie_cuda_span ints,lie_cuda_span pointers,lie_qwen_graph_tables *t,lie_error *e) {
    return prepare(c,o,o?o->capacity:0,0,v,position,rows,sizes,pinned,ints,pointers,t,e);
}
lie_status lie_qwen_graph_tables_storage_prepare(const lie_qwen_mlx_config *c,const lie_cuda_qwen_graph_options *o,uint32_t capacity,
    const lie_cuda_qwen_state_view *v,uint32_t position,uint32_t rows,const lie_qwen_graph_table_sizes *sizes,
    void *pinned,lie_cuda_span ints,lie_cuda_span pointers,lie_qwen_graph_tables *t,lie_error *e) {
    return prepare(c,o,capacity,1,v,position,rows,sizes,pinned,ints,pointers,t,e);
}
