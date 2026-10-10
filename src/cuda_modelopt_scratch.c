/* SPDX-License-Identifier: MIT */
/* Shared C17 CUDA resource accounting for original ModelOpt numerical scratch. */
#include "lie/cuda_modelopt_scratch.h"
#include "lie/cuda_modelopt_face.h"
#include "lie/cuda_modelopt_hc.h"
#include "lie/cuda_nvfp4_shared.h"
#include "lie/cuda_gdn.h"
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_cuda_modelopt_scratch {
    pthread_t owner;
    lie_cuda_resident_store *store;
    lie_cuda_modelopt_scratch_layout layout;
    lie_cuda_span span[LIE_MODELOPT_SCRATCH_COUNT];
};
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
static void maximum(uint64_t *current,uint64_t candidate) {
    if(candidate>*current)*current=candidate;
}
static lie_status hc(const lie_qwen_mlx_config *cfg,uint32_t rows,uint32_t inject,
    lie_cuda_modelopt_scratch_layout *l,lie_error *e) {
    lie_cuda_modelopt_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,
        .dims=cfg->hidden,.streams=cfg->hc_streams,.low=cfg->hc_lowrank,
        .has_inject=inject,.epsilon=(float)cfg->rms_epsilon};
    lie_cuda_modelopt_hc_sizes z;
    lie_status s=lie_cuda_modelopt_hc_plan(&a,&z,e);if(s!=LIE_OK)return s;
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_DOWN_F32],z.down.output_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_HC_DOWN_PARTIALS],z.down.partial_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_HC_UP_PARTIALS],z.up.partial_bytes);
    return LIE_OK;
}
static lie_status face(const lie_cuda_qwen_modelopt_face_weights *source,
    uint32_t rows,uint32_t prefill,uint32_t prefill_fp8,uint32_t compute_major,
    uint32_t bank,lie_cuda_modelopt_scratch_layout *l,lie_error *e) {
    lie_cuda_qwen_modelopt_face_weights copy=*source;
    /* The original lazy predicate can choose the prompt kernel or the lane
     * kernel. Admission reserves the larger lane-path partials once. */
    for(uint32_t i=0;i<copy.count;++i)
        if(copy.run[i].kind==LIE_QWEN_DENSE_MXFP8 && !copy.run[i].mx_prompt_fold)
            copy.run[i].mx_prompt_fold=2;
    lie_cuda_modelopt_face_args a={.abi_version=LIE_CUDA_MODELOPT_FACE_ABI,.struct_bytes=sizeof(a),
        .m=rows,.x_stride=copy.columns,.compute_major=compute_major,
        .prefill=prefill,.prefill_fp8=prefill_fp8 && !copy.force_lane,.face=&copy};
    lie_cuda_modelopt_face_sizes z;
    lie_status s=lie_cuda_modelopt_face_plan(&a,&z,e);if(s!=LIE_OK)return s;
    maximum(&l->bytes[bank?LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_B:
        LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_A],z.temporary_bytes);
    maximum(&l->bytes[bank?LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B:
        LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A],z.partial_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_FP8_X],z.fp8_x_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_FP8_ROW_SCALE],z.fp8_row_scale_bytes);
    return LIE_OK;
}
static lie_status ple(const lie_cuda_qwen_modelopt_ple_weights *w,uint32_t rows,
    lie_cuda_modelopt_scratch_layout *l,lie_error *e) {
    for(uint32_t i=0;i<2;++i) {
        lie_cuda_qwen_bf16_mm_args a={.abi_version=1,.struct_bytes=sizeof(a),
            .m=rows,.n=i?w->value_rows:w->key_rows,.k=w->columns,
            .input_stride=w->columns};
        lie_cuda_qwen_bf16_mm_sizes z;
        lie_status s=lie_cuda_qwen_bf16_mm_plan(&a,&z,e);if(s!=LIE_OK)return s;
        maximum(&l->bytes[i?LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B:
            LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A],z.partial_bytes);
    }
    return LIE_OK;
}
static lie_status plain_shared(const lie_qwen_mlx_config *cfg,uint32_t rows,uint32_t prefill,
    lie_cuda_modelopt_scratch_layout *l,lie_error *e) {
    lie_cuda_nvfp4_shared_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .m=rows,.n=2*cfg->moe_width,.k=cfg->hidden,
        .x_stride=cfg->hidden};
    lie_cuda_nvfp4_shared_sizes z;
    lie_status s=lie_cuda_nvfp4_shared_plan(&a,&z,e);if(s!=LIE_OK)return s;
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_SHARED_GATE_UP],z.output_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A],z.partial_bytes);
    a.n=cfg->hidden;a.k=cfg->moe_width;
    a.x_stride=(cfg->top_k+1)*cfg->moe_width;a.f32=!prefill;
    s=lie_cuda_nvfp4_shared_plan(&a,&z,e);if(s!=LIE_OK)return s;
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_SHARED_DOWN],z.output_bytes);
    maximum(&l->bytes[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B],z.partial_bytes);
    return LIE_OK;
}
lie_status lie_cuda_modelopt_scratch_plan(const lie_qwen_modelopt_text_weights *host,
    const lie_cuda_modelopt_text_weights *w,const lie_cuda_modelopt_scratch_options *o,
    lie_cuda_modelopt_scratch_layout *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !cfg->layers ||
       !w || !out || !o ||
       o->abi_version!=LIE_CUDA_MODELOPT_SCRATCH_ABI || o->struct_bytes!=sizeof(*o) ||
       !o->rows || o->rows>65535 || !o->max_ends || o->max_ends>o->rows ||
       o->prefill>1 || o->moe_prefill>2 || o->prefill_fp8>1 ||
       o->compute_major<8 || !o->device_budget_bytes ||
       cfg->moe_width>UINT32_MAX/2 ||
       ((uint64_t)cfg->top_k+1)*cfg->moe_width>UINT32_MAX ||
       !w->submitted || w->failed || w->loaded_layers!=cfg->layers ||
       w->loaded_ple!=cfg->ple_count || !w->layer ||
       w->layer_capacity<cfg->layers || w->ple_capacity<cfg->ple_count ||
       (cfg->ple_count && !w->ple))
        return fail(e,LIE_INVALID,"Invalid ModelOpt scratch model or envelope");
    lie_cuda_modelopt_scratch_layout l={.options=*o};lie_status s;
    l.options.moe_prefill=o->moe_prefill==2?o->prefill:o->moe_prefill;
    for(uint32_t i=0;i<cfg->layers;++i) {
        const lie_cuda_qwen_modelopt_layer_weights *layer=w->layer+i;
        for(uint32_t j=0;j<2;++j) {
            s=hc(cfg,o->rows,layer->hc[j].has_inject,&l,e);if(s!=LIE_OK)return s;
        }
        s=face(&layer->branch.input,o->rows,o->prefill,
            o->prefill_fp8 && o->prefill,o->compute_major,0,&l,e);
        if(s!=LIE_OK)return s;
        s=face(&layer->branch.output,o->rows,o->prefill,
            o->prefill_fp8 && o->prefill,o->compute_major,0,&l,e);
        if(s!=LIE_OK)return s;
        if(layer->shared_face) {
            s=face(&layer->moe.face.shared.gate_up,o->rows,l.options.moe_prefill,
                o->prefill_fp8 && l.options.moe_prefill,o->compute_major,0,&l,e);
            if(s!=LIE_OK)return s;
            maximum(&l.bytes[LIE_MODELOPT_SCRATCH_SHARED_GATE_UP],
                (uint64_t)o->rows*layer->moe.face.shared.gate_up.rows*2);
            s=face(&layer->moe.face.shared.down,o->rows,l.options.moe_prefill,
                o->prefill_fp8 && l.options.moe_prefill,o->compute_major,1,&l,e);
            if(s!=LIE_OK)return s;
            maximum(&l.bytes[LIE_MODELOPT_SCRATCH_SHARED_DOWN],
                (uint64_t)o->rows*layer->moe.face.shared.down.rows*2);
        } else {
            s=plain_shared(cfg,o->rows,l.options.moe_prefill,&l,e);if(s!=LIE_OK)return s;
        }
    }
    l.bytes[LIE_MODELOPT_SCRATCH_SHARED_ACTIVATION]=
        (uint64_t)o->rows*cfg->moe_width*2;
    uint32_t head_rows=o->prefill?o->max_ends:o->rows;
    s=hc(cfg,head_rows,w->tail.mixer.has_inject,&l,e);if(s!=LIE_OK)return s;
    s=face(&w->tail.head,head_rows,o->prefill,
        o->prefill_fp8 && o->prefill,o->compute_major,0,&l,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<cfg->ple_count;++i) {
        s=ple(w->ple+i,o->rows,&l,e);if(s!=LIE_OK)return s;
    }
    l.bytes[LIE_MODELOPT_SCRATCH_ENDS_I64]=(uint64_t)o->max_ends*8;
    l.bytes[LIE_MODELOPT_SCRATCH_SELECTED_H]=(uint64_t)o->max_ends*cfg->hidden*cfg->hc_streams*2;
    l.bytes[LIE_MODELOPT_SCRATCH_SELECTED_PSS]=(uint64_t)o->max_ends*(cfg->hidden/256)*cfg->hc_streams*4;
    l.bytes[LIE_MODELOPT_SCRATCH_GATHER_STATUS]=4;
    l.bytes[LIE_MODELOPT_SCRATCH_EMBEDDING_STATUS]=4;
    l.bytes[LIE_MODELOPT_SCRATCH_MOE_COUNTS]=(uint64_t)cfg->layers*16;
    uint64_t tile=o->prefill?(o->rows<256?o->rows:256):o->rows;
    uint32_t attention=0;
    for(uint32_t i=0;i<cfg->layers;++i)
        attention+=cfg->layer_types[i]==LIE_QWEN_ATTENTION;
    l.bytes[LIE_MODELOPT_SCRATCH_FAULT_WORK]=(uint64_t)cfg->ple_count*16+
        (uint64_t)attention*(24+16*tile);
    if(o->prefill && attention<cfg->layers) {
        lie_cuda_gdn_args g={.abi_version=LIE_CUDA_GDN_ABI,
            .struct_bytes=sizeof(g),.mode=LIE_GDN_PREFILL,
            .rows=o->rows,.nk=cfg->key_heads,.nv=cfg->value_heads,
            .epsilon=(float)cfg->rms_epsilon};
        lie_cuda_gdn_sizes gz;
        s=lie_cuda_gdn_layout(&g,&gz,e);if(s!=LIE_OK)return s;
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_Q]=gz.bytes[LIE_GDN_Q];
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_K]=gz.bytes[LIE_GDN_K];
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_V]=gz.bytes[LIE_GDN_V];
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_G]=gz.bytes[LIE_GDN_G];
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_BETA]=gz.bytes[LIE_GDN_BETA];
        l.bytes[LIE_MODELOPT_SCRATCH_GDN_Y]=gz.bytes[LIE_GDN_Y];
    }
    for(uint32_t i=0;i<LIE_MODELOPT_SCRATCH_COUNT;++i) {
        if(l.bytes[i]>UINT64_MAX-l.total_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt scratch total bytes overflow");
        l.total_bytes+=l.bytes[i];
    }
    if(l.total_bytes>o->device_budget_bytes || l.total_bytes>SIZE_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"ModelOpt scratch exceeds device budget");
    *out=l;return LIE_OK;
}
lie_status lie_cuda_modelopt_scratch_create(const lie_qwen_modelopt_text_weights *host,
    const lie_cuda_modelopt_text_weights *weights,const lie_cuda_modelopt_scratch_options *o,
    lie_cuda_memory *memory,lie_cuda_modelopt_scratch **out,lie_error *e) {
    if(!memory || !out || *out)return fail(e,LIE_INVALID,"Invalid ModelOpt scratch parent or destination");
    lie_cuda_modelopt_scratch_layout layout;
    lie_status s=lie_cuda_modelopt_scratch_plan(host,weights,o,&layout,e);if(s!=LIE_OK)return s;
    lie_cuda_modelopt_scratch *r=calloc(1,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate ModelOpt scratch owner");
    *out=r;r->owner=pthread_self();r->layout=layout;
    s=lie_cuda_resident_store_create(memory,LIE_MODELOPT_SCRATCH_COUNT,layout.total_bytes,&r->store,e);
    if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<LIE_MODELOPT_SCRATCH_COUNT;++i)if(layout.bytes[i]) {
        s=lie_cuda_resident_allocate(r->store,layout.bytes[i],r->span+i,e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_scratch_borrow(lie_cuda_modelopt_scratch *r,
    lie_cuda_modelopt_scratch_view *out,lie_error *e) {
    if(!r || !out || !r->store)
        return fail(e,LIE_INVALID,"Missing complete ModelOpt scratch owner or view");
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt scratch borrow requires its creator");
    lie_cuda_resident_store_state state;
    lie_status s=lie_cuda_resident_store_snapshot(r->store,&state,e);if(s!=LIE_OK)return s;
    if(state.failed)return fail(e,LIE_BACKEND_FAILED,"ModelOpt scratch is poisoned");
    for(uint32_t i=0;i<LIE_MODELOPT_SCRATCH_COUNT;++i)
        if(r->layout.bytes[i] && (!r->span[i].data || r->span[i].bytes<r->layout.bytes[i]))
            return fail(e,LIE_BACKEND_FAILED,"ModelOpt scratch array is incomplete");
    *out=(lie_cuda_modelopt_scratch_view){.layout=&r->layout,
        .stream=lie_cuda_resident_store_stream(r->store)};
    for(uint32_t i=0;i<LIE_MODELOPT_SCRATCH_COUNT;++i)out->span[i]=r->span[i];
    return LIE_OK;
}
lie_status lie_cuda_modelopt_scratch_close(lie_cuda_modelopt_scratch **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ModelOpt scratch close handle");
    lie_cuda_modelopt_scratch *r=*out;if(!r)return LIE_OK;
    if(!pthread_equal(r->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"ModelOpt scratch belongs to another thread");
    lie_status s=lie_cuda_resident_store_close(&r->store,e);if(s!=LIE_OK)return s;
    free(r);*out=NULL;return LIE_OK;
}
