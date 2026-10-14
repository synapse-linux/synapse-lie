/* SPDX-License-Identifier: MIT */
/* Invocation/lifetime fixture only. No weights are read, no arithmetic is
 * evaluated and no device is queried. Numerical acceptance is separate. */
#include "lie/glm53_session.h"
#include "../src/models/glm53/kda_chunk_internal.h"
#include "../src/models/glm53/batch_internal.h"
#include <string.h>
#include <math.h>
static lie_status graph_record(const char *);
static lie_status graph_scope_status(void);
#define GLM_BATCH_RECORD 1
#define main lifetime_main
#include "glm53_session_lifetime.c"
#undef main
static unsigned graph_calls,inject_call,blocks,block_tokens,expected_position;
static unsigned kda_calls,dsa_calls,route_calls,routed_calls,unique_calls,head_calls;
static unsigned kda_chunk_calls;
static int inject_kda_chunk;
static unsigned fault_reads,logit_reads,writes;
static unsigned map_begins,map_ends,groups,paired_groups,pack_families;
static unsigned dense_pairs,dense_calls;
static unsigned compact_groups;
static unsigned heads_k_calls,heads_v_calls;
static unsigned mha_calls;
static int inject_mha;
static unsigned sparse_calls;
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
static const lie_glm53_gpu_buffer *diagnostic_head;
#endif
static int inject_sparse;
static unsigned hc_mix_calls,hc_pre_calls,hc_expand_calls,bf16_indexer_calls;
static unsigned bf16_matrix_calls;
static unsigned router_matrix_calls;
static unsigned direct_q8_calls,direct_router_calls;
static unsigned decode_groups,decode_resets;
static unsigned decode_kda_calls,decode_dsa_calls,decode_pool_calls,decode_index_calls,decode_attention_calls;
static unsigned decode_split_attention_calls;
static unsigned scalar_index_calls;
static int inject_decode_index;
static unsigned decode_heads_k,decode_heads_v,scalar_heads;
static int inject_decode_heads;
static unsigned decode_lowrank_calls,scalar_lowrank_calls;
static unsigned inject_lowrank;
static int inject_decode,late_cancel,failed_read;
static int failed_drain;
static int injected_fault,nonfinite,cancel_on_kda,inject_second_block;
static int inject_routed,inject_down,inject_heads,inject_hc,inject_direct,inject_dense;
static unsigned final_identity_action,final_identity_checks;
static lie_glm53_session *active;
typedef struct state_bindings {
    lie_glm53_gpu_buffer *kda_state[34],*kda_conv[34];
    lie_glm53_gpu_buffer *dsa_latent[11],*dsa_pool[11],*dsa_tail[11];
} state_bindings;
static state_bindings persistent;
static unsigned hc_decode_calls,hc_fused_decode_calls,inject_hc_decode;
#include "glm53_projection_inventory.inc"
lie_status __real_lie_gguf_payload_check_identity(const lie_gguf_payload *,lie_error *);
static void *cancel_at_publication(void *unused) {
    (void)unused;lie_glm53_session_cancel(active);return NULL;
}
/* Test-only link wrapper. Retain the real read-only identity check, then
 * inject precisely after completed logits staging and before publication.
 * A joined second thread makes cancellation deterministic without sleeps. */
lie_status __wrap_lie_gguf_payload_check_identity(const lie_gguf_payload *p,lie_error *e) {
    lie_status status=__real_lie_gguf_payload_check_identity(p,e);
    if(final_identity_action && logit_reads) {
        CHECK(status==LIE_OK && !scope_active);
        unsigned action=final_identity_action;final_identity_action=0;
        ++final_identity_checks;
        if(action==1) {
            pthread_t thread;
            CHECK(!pthread_create(&thread,NULL,cancel_at_publication,NULL));
            CHECK(!pthread_join(thread,NULL));
        } else {
            CHECK(action==2);
            if(e)snprintf(e->message,sizeof(e->message),"Injected final GGUF identity failure");
            return LIE_INVALID;
        }
    }
    return status;
}
static lie_status graph_record(const char *name) {
    ++graph_calls;
    if(!strcmp(name,"lie_glm53_gpu_qwen_matvec"))++head_calls;
    return inject_call && graph_calls==inject_call?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status graph_scope_status(void) {
    return failed_drain?LIE_BACKEND_FAILED:LIE_OK;
}
#define GO(name) do {lie_status st=graph_record(name);if(st!=LIE_OK)return st;} while(0)
lie_status lie_glm53_gpu_embedding(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t width,uint32_t vocab,
    uint32_t token,lie_error *e) {
    CHECK(scope_active && type==8 && width==4096 && vocab==154880 && token<vocab);
    inventory_begin(g,w,expected_position+1,0);
    ++numeric_calls;GO("lie_glm53_gpu_embedding");return LIE_OK;
}
lie_status lie_glm53_gpu_matvec(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,int round,lie_error *e) {
    WEIGHT(w,type,k,m,banks);
    if(type==8 && k==128)++scalar_lowrank_calls;
    ++numeric_calls;GO("lie_glm53_gpu_matvec");return LIE_OK;
}
lie_status lie_glm53_gpu_hc_decode(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && !inventory_prefill);
    CHECK(w->bytes==786432 && x->bytes==65536 && out->bytes==96);
    WEIGHT(w,30,16384,24,1);
    ++numeric_calls;++hc_decode_calls;GO("lie_glm53_gpu_hc_decode");
    return hc_decode_calls==inject_hc_decode?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_glm53_gpu_hc_fused_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && !inventory_prefill);
    CHECK(collapsed->bytes==16384 && split->bytes==96 && scratch->bytes>=800);
    CHECK(residual->bytes==65536 && fn->bytes==786432 && scale->bytes==12 && base->bytes==96);
    lie_status binding=inventory_record(g,fn,30,16384,24,1,
        "lie_glm53_gpu_hc_decode",e);
    if(binding!=LIE_OK)return binding;
    ++numeric_calls;++hc_decode_calls;++hc_fused_decode_calls;
    GO("lie_glm53_gpu_hc_decode");
    return hc_decode_calls==inject_hc_decode?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_glm53_gpu_hc_split_collapse_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && !inventory_prefill);
    CHECK(collapsed->bytes==16384 && split->bytes==96 && residual->bytes==65536 &&
        mix->bytes==96 && scale->bytes==12 && base->bytes==96);
    return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_matvec(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *w,uint32_t type,
    uint32_t k,uint32_t m,uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,
    uint32_t rows,lie_error *e) {
    WEIGHT(w,type,k,m,banks);
    ++numeric_calls;GO("lie_glm53_gpu_qwen_matvec");
    if(k==128) {
        CHECK(scope_active && !g->routes_buffer && type==8 && m==8192 && banks==1 && !bank && rows==1);
        CHECK(w->bytes==1114112 && x->bytes==512 && out->bytes==32768 && scratch->bytes>=148);
        CHECK(out!=scratch && out!=x && out!=w);
        ++decode_lowrank_calls;
        if(inject_lowrank==decode_lowrank_calls)return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_matvecs(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,
    const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e) {
    CHECK(scope_active && count>=2 && count<=3);
    for(unsigned i=0;i<count;++i) {
        CHECK(p[i].bank==0 && (p[i].rows_per_wave==1 || p[i].rows_per_wave==4));
        WEIGHT(p[i].weights,p[i].type,k,p[i].rows,p[i].banks);
    }
    ++numeric_calls;GO("lie_glm53_gpu_qwen_matvecs");return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_matvecs_decode(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,
    const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e) {
    /* A one-token prefill tail/head must retain the prefill dispatch. */
    CHECK(!inventory_prefill && scope_active && count>=1 && count<=3);
    if(count==3 && p[0].type==12) {
        CHECK(k==4096 && p[1].type==12 && p[2].type==8);
        for(unsigned i=0;i<3;++i)
            CHECK(p[i].rows==8192 && p[i].banks==1 && !p[i].bank &&
                  p[i].rows_per_wave==1);
    }
    if(count==1)return lie_glm53_gpu_qwen_matvec(g,p[0].out,scratch,
        p[0].weights,p[0].type,k,p[0].rows,p[0].banks,p[0].bank,x,
        p[0].rows_per_wave,e);
    return lie_glm53_gpu_qwen_matvecs(g,scratch,x,k,p,count,e);
}
static void remember_state(lie_glm53_gpu_buffer **saved,lie_glm53_gpu_buffer *current) {
    CHECK(current);
    if(*saved)CHECK(*saved==current);else *saved=current;
}
static void distinct_layer_states(void) {
    lie_glm53_gpu_buffer *all[101];unsigned count=0;
    for(unsigned layer=0;layer<34;++layer) {
        all[count++]=persistent.kda_conv[layer];all[count++]=persistent.kda_state[layer];
    }
    for(unsigned layer=0;layer<11;++layer) {
        all[count++]=persistent.dsa_latent[layer];all[count++]=persistent.dsa_pool[layer];
        all[count++]=persistent.dsa_tail[layer];
    }
    CHECK(count==101);
    for(unsigned i=0;i<count;++i) {
        CHECK(all[i]);
        for(unsigned j=0;j<i;++j)CHECK(all[i]!=all[j]);
    }
}
lie_status lie_glm53_gpu_kda(lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *b,
    uint32_t heads,lie_error *e) {
    unsigned i=decode_kda_calls%34;
    CHECK(scope_active && heads==64 && b);
    CHECK(b[GLM_KDA_CONV]->bytes==9*8192*4 && b[GLM_KDA_STATE]->bytes==64*128*128*4);
    remember_state(&persistent.kda_conv[i],b[GLM_KDA_CONV]);
    remember_state(&persistent.kda_state[i],b[GLM_KDA_STATE]);
    ++decode_kda_calls;++numeric_calls;GO("lie_glm53_gpu_kda");return LIE_OK;
}
lie_status lie_glm53_gpu_store_latent(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *x,uint32_t position,uint32_t capacity,lie_error *e) {
    unsigned i=decode_dsa_calls%11;
    CHECK(scope_active && position==expected_position && position<capacity);
    CHECK(out->bytes==capacity*1024ull && x->bytes==512*4);
    remember_state(&persistent.dsa_latent[i],out);
    ++decode_dsa_calls;++numeric_calls;GO("lie_glm53_gpu_store_latent");return LIE_OK;
}
lie_status lie_glm53_gpu_pool(lie_glm53_gpu *g,lie_glm53_gpu_buffer *pool,
    lie_glm53_gpu_buffer *tail,const lie_glm53_gpu_buffer *raw,const lie_glm53_gpu_buffer *gate,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,
    uint32_t position,uint32_t capacity,lie_error *e) {
    CHECK(decode_dsa_calls);unsigned i=(decode_dsa_calls-1)%11;
    CHECK(scope_active && position==expected_position && position<capacity);
    CHECK(pool->bytes==(capacity/4?capacity/4:1)*256ull && tail->bytes==4096);
    remember_state(&persistent.dsa_pool[i],pool);remember_state(&persistent.dsa_tail[i],tail);
    ++decode_pool_calls;++numeric_calls;GO("lie_glm53_gpu_pool");return LIE_OK;
}
static lie_status record_index(lie_glm53_gpu *g,lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,
    const lie_glm53_gpu_buffer *query,const lie_glm53_gpu_buffer *weights,
    uint32_t visible,uint32_t capacity,int parallel,lie_error *e) {
    CHECK(decode_dsa_calls);unsigned i=(decode_dsa_calls-1)%11;
    CHECK(scope_active && visible==expected_position+1 && visible<=capacity);
    CHECK(selected->bytes==2051*4 && pool==persistent.dsa_pool[i]);
    if(parallel)++decode_index_calls;else ++scalar_index_calls;
    ++numeric_calls;GO(parallel?"lie_glm53_gpu_index_decode":"lie_glm53_gpu_index");
    return parallel && inject_decode_index?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_glm53_gpu_index(lie_glm53_gpu *g,lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,
    const lie_glm53_gpu_buffer *query,const lie_glm53_gpu_buffer *weights,
    uint32_t visible,uint32_t capacity,lie_error *e) {
    return record_index(g,selected,scores,pool,query,weights,visible,capacity,0,e);
}
lie_status lie_glm53_gpu_index_decode(lie_glm53_gpu *g,lie_glm53_gpu_buffer *selected,
    lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,
    const lie_glm53_gpu_buffer *query,const lie_glm53_gpu_buffer *weights,
    uint32_t visible,uint32_t capacity,lie_error *e) {
    CHECK(decode_resets==1);
    return record_index(g,selected,scores,pool,query,weights,visible,capacity,1,e);
}
lie_status lie_glm53_gpu_latent_attention(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *cache,
    const lie_glm53_gpu_buffer *ids,uint32_t visible,uint32_t capacity,lie_error *e) {
    CHECK(decode_dsa_calls);unsigned i=(decode_dsa_calls-1)%11;
    CHECK(scope_active && visible==expected_position+1 && visible<=capacity);
    CHECK(cache==persistent.dsa_latent[i] && out->bytes==64*512*4 && q->bytes==64*512*4);
    ++decode_attention_calls;++numeric_calls;GO("lie_glm53_gpu_latent_attention");return LIE_OK;
}
lie_status lie_glm53_gpu_latent_attention_split(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *q,
    const lie_glm53_gpu_buffer *cache,const lie_glm53_gpu_buffer *ids,
    lie_glm53_gpu_buffer *scratch,uint32_t visible,uint32_t capacity,
    lie_error *e) {
    CHECK(scratch && scratch->bytes>=LIE_GLM53_DSA_DECODE_SCRATCH_BYTES);
    ++decode_split_attention_calls;
    return lie_glm53_gpu_latent_attention(g,out,q,cache,ids,visible,capacity,e);
}
lie_status lie_glm53_gpu_project_heads(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    uint32_t heads,const lie_glm53_gpu_buffer *x,lie_error *e) {
    WEIGHT(w,type,k,m,heads);
    ++scalar_heads;++numeric_calls;GO("lie_glm53_gpu_project_heads");return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_decode_heads(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,
    uint32_t k,uint32_t m,lie_error *e) {
    WEIGHT(w,8,k,m,64);
    CHECK(scope_active && !g->routes_buffer &&
        ((k==256 && m==512) || (k==512 && m==256)));
    CHECK(w->bytes==8912896 && x->bytes==64u*k*4u && out->bytes==64u*m*4u);
    CHECK(scratch->bytes>=64u*(k/32)*36u+256u && out!=scratch && out!=x && out!=w);
    if(k==256) {
        ++decode_heads_k;CHECK(decode_heads_k==decode_dsa_calls && decode_heads_k==decode_heads_v+1);
    } else {
        ++decode_heads_v;CHECK(decode_heads_v==decode_heads_k && decode_heads_v==decode_attention_calls);
    }
    ++numeric_calls;GO("decode_heads");
    return inject_decode_heads==(k==256?1:2)?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_glm53_gpu_write(lie_glm53_gpu *g,lie_glm53_gpu_buffer *x,
    const void *data,size_t n,lie_error *e) {
    CHECK(!scope_active && data && n<=x->bytes);++writes;GO("write");return LIE_OK;
}
lie_status lie_glm53_gpu_read(lie_glm53_gpu *g,const lie_glm53_gpu_buffer *x,
    void *data,size_t n,lie_error *e) {
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
    if(scope_active) {
        CHECK(x==diagnostic_head && data &&
              n==block_tokens*sizeof(uint32_t) && n<=x->bytes);
        uint32_t *counts=data;
        for(unsigned i=0;i<block_tokens;++i) {
            unsigned visible=expected_position+i+1;
            counts[i]=visible<=2048?0:
                (i==0 || expected_position+i==2048)?
                    (visible/4)|0x80000000u:512u;
        }
        diagnostic_head=NULL;
        return LIE_OK;
    }
#endif
    CHECK(!scope_active && data && n<=x->bytes);GO("read");
    if(n==4) {
        *(uint32_t *)data=(uint32_t)injected_fault;++fault_reads;
        if(late_cancel)lie_glm53_session_cancel(active);
    }
    else {
        CHECK(n==154880*sizeof(float));++logit_reads;
        float *out=data;for(unsigned i=0;i<154880;++i)out[i]=nonfinite?NAN:17.0f;
    }
    if(failed_read && n!=4)return LIE_BACKEND_FAILED;
    return LIE_OK;
}
lie_status lie_glm53_gpu_copy(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *x,size_t n,lie_error *e) {
    CHECK(scope_active && out!=x && out->bytes>=n && x->bytes>=n && n==4);
    ++decode_resets;GO("decode_reset");return LIE_OK;
}
lie_status lie_glm53_gpu_argmax(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *x,uint32_t width,uint32_t rows,lie_error *e) {
    CHECK(out && x && width==154880 && rows>0 && rows<=16);
    ++numeric_calls;GO("argmax");return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_decode_experts(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *shared,const lie_glm53_gpu_buffer *x,
    const lie_glm53_gpu_buffer *ids,const lie_glm53_gpu_buffer *rw,
    const lie_glm53_gpu_buffer *const w[3],lie_error *e) {
    WEIGHT(w[0],16,4096,2048,288);
    WEIGHT(w[1],16,4096,2048,288);
    WEIGHT(w[2],10,2048,4096,288);
    CHECK(scope_active && !g->routes_buffer && b && w);
    CHECK(b[GB_SCRATCH]->bytes>=18432 && b[GB_MAPS]->bytes>=32 &&
        b[GB_FAULT]->bytes==4 && b[GB_EXPERT]->bytes>=131072);
    CHECK(b[GB_FF_GATE]->bytes>=65536 && b[GB_FF_UP]->bytes>=65536 &&
        b[GB_FF_MID]->bytes>=65536);
    CHECK(out->bytes==16384 && shared->bytes==16384 && x->bytes==16384 &&
        ids->bytes==32 && rw->bytes==32);
    CHECK(w[0]->bytes==622854144 && w[1]->bytes==622854144 &&
        w[2]->bytes==792723456);
    CHECK(out!=shared && out!=x && out!=b[GB_EXPERT]);
    ++decode_groups;GO("decode_experts");
    if(inject_decode==1)return LIE_BACKEND_FAILED;
    if(inject_decode==2)lie_glm53_session_cancel(active);
    return LIE_OK;
}
lie_status lie_glm53_gpu_embedding_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,
    const lie_glm53_gpu_buffer *ids,uint32_t t,lie_error *e) {
    CHECK(scope_active && t && t<=2048 && out->bytes>=t*16384ull && ids->bytes>=t*4ull);
    if(blocks)expected_position+=block_tokens;
    ++blocks;block_tokens=t;
    inventory_begin(g,w,expected_position+t,1);
    if(inject_second_block && blocks==2)return LIE_BACKEND_FAILED;
    GO("embedding");return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_mmq(lie_glm53_gpu *g,const lie_glm53_mmq_plan *p,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,
    const lie_glm53_gpu_buffer *ids,lie_error *e) {
    WEIGHT(w,p->type,p->columns,p->rows,p->experts);
    CHECK(scope_active && p->tokens==block_tokens);
    CHECK(out->bytes>=p->output_bytes && x->bytes>=p->input_bytes &&
        w->bytes>=p->weight_bytes && scratch->bytes>=p->scratch_bytes);
    CHECK(out!=scratch && out!=x && out!=w);
    CHECK(p->experts==1 && !ids && !p->unique_inputs);
    GO("mmq");return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_dense(lie_glm53_gpu *g,const lie_glm53_dense_plan *p,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,
    const lie_glm53_dense_projection *d,uint32_t count,lie_error *e) {
    CHECK(scope_active && p && d && count && count<=2 && p->tokens==block_tokens);
    lie_glm53_dense_plan canonical;
    CHECK(lie_glm53_dense_plan_make(p->columns,p->rows,p->tokens,&canonical,e)==LIE_OK);
    CHECK(!memcmp(p,&canonical,sizeof(canonical)) && scratch->bytes>=p->scratch_bytes);
    CHECK(x->bytes>=p->input_bytes && scratch!=x && !g->routes_buffer);
    for(unsigned i=0;i<count;++i) {
        WEIGHT(d[i].weights,8,p->columns,p->rows,1);
        CHECK(d[i].out->bytes>=p->output_bytes && d[i].weights->bytes>=p->weight_bytes);
        CHECK(d[i].out!=scratch && d[i].out!=x && d[i].out!=d[i].weights);
        for(unsigned j=0;j<i;++j)CHECK(d[i].out!=d[j].out && d[i].out!=d[j].weights);
    }
    dense_calls+=count;if(count==2)++dense_pairs;
    GO("dense_q8");
    if(inject_dense==(int)count)return LIE_BACKEND_FAILED;
    return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_dense_prepared(lie_glm53_gpu *g,
    const lie_glm53_dense_plan *p,const lie_glm53_gpu_buffer *packed,
    const lie_glm53_dense_projection *d,lie_error *e) {
    CHECK(scope_active && p && packed && d && p->tokens==block_tokens &&
        p->mode!=LIE_GLM53_DENSE_F16 && packed->bytes>=p->scratch_bytes &&
        !g->routes_buffer);
    lie_status binding=inventory_record(g,d->weights,8,p->columns,p->rows,1,
        "lie_glm53_gpu_qwen_dense",e);
    if(binding!=LIE_OK)return binding;
    CHECK(d->out->bytes>=p->output_bytes && d->weights->bytes>=p->weight_bytes &&
        d->out!=packed && d->out!=d->weights && packed!=d->weights);
    ++dense_calls;GO("dense_q8");
    if(inject_dense==1)return LIE_BACKEND_FAILED;
    return LIE_OK;
}
lie_status lie_glm53_gpu_q8_reconstruct(lie_glm53_gpu *g,
    const lie_glm53_q8_recon_plan *p,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,
    lie_glm53_gpu_buffer *workspace,lie_error *e) {
    CHECK(scope_active && p && p->tokens==block_tokens &&
        p->tokens>=1024 && !g->routes_buffer);
    lie_glm53_q8_recon_plan canonical;
    CHECK(lie_glm53_q8_recon_plan_make(p->columns,p->rows,p->tokens,
        &canonical,e)==LIE_OK);
    CHECK(!memcmp(p,&canonical,sizeof(canonical)));
    lie_status binding=inventory_record(g,w,8,p->columns,p->rows,1,
        "lie_glm53_gpu_qwen_dense",e);
    if(binding!=LIE_OK)return binding;
    CHECK(out->bytes>=p->output_bytes && x->bytes>=p->input_bytes &&
        w->bytes>=p->weight_bytes && workspace->bytes>=p->workspace_bytes &&
        out!=x && out!=w && out!=workspace && x!=w && x!=workspace &&
        w!=workspace);
    ++dense_calls;GO("dense_q8");
    if(inject_dense==1)return LIE_BACKEND_FAILED;
    return LIE_OK;
}
lie_status lie_glm53_gpu_routes_begin(lie_glm53_gpu *g,lie_glm53_gpu_buffer *maps,
    const lie_glm53_gpu_buffer *ids,uint32_t t,uint32_t ex,uint32_t u,
    lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && t==block_tokens && ex==288 && u==8);
    lie_glm53_mmq_routes r;CHECK(lie_glm53_mmq_routes_make(t,ex,u,&r,e)==LIE_OK);
    CHECK(maps->bytes>=r.bytes && ids->bytes>=r.assignments*4ull && maps!=ids);
    GO("maps_begin");++map_begins;g->routes_buffer=maps;g->routes_plan=r;
    *ticket=(lie_glm53_gpu_routes_ticket){g,++g->routes_epoch};return LIE_OK;
}
lie_status lie_glm53_gpu_routes_end(lie_glm53_gpu *g,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    CHECK(scope_active && lie_glm53_routes_ticket_valid(g,ticket,g->routes_epoch,g->routes_buffer!=NULL));
    GO("maps_end");++map_ends;g->routes_buffer=NULL;return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_mmq_group(lie_glm53_gpu *g,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *x,const lie_glm53_mmq_projection *p,uint32_t n,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    CHECK(scope_active && n && n<=16);
    lie_glm53_mmq_plan plans[16];for(unsigned i=0;i<n;++i)plans[i]=p[i].plan;
    lie_glm53_mmq_group group;CHECK(lie_glm53_mmq_group_make(plans,n,&group,e)==LIE_OK);
    CHECK(group.scratch_bytes<=scratch->bytes && group.families==1);
    if(p[0].plan.experts>1) {
        CHECK(lie_glm53_routes_ticket_valid(g,ticket,g->routes_epoch,g->routes_buffer!=NULL));
        CHECK(p[0].plan.tokens==g->routes_plan.tokens &&
            p[0].plan.experts==g->routes_plan.experts && p[0].plan.slots==g->routes_plan.slots);
    }else CHECK(!ticket);
    for(unsigned i=0;i<n;++i) {
        const lie_glm53_mmq_plan *m=&group.plan[i];
        WEIGHT(p[i].weights,m->type,m->columns,m->rows,m->experts);
        CHECK(m->tokens==block_tokens && p[i].out->bytes>=m->output_bytes &&
            x->bytes>=m->input_bytes && p[i].weights->bytes>=m->weight_bytes);
        CHECK(p[i].out!=x && p[i].out!=scratch && p[i].out!=g->routes_buffer);
        if(m->experts>1) {
            CHECK(m->experts==288 && m->slots==8 && m->type==(m->unique_inputs?10u:16u));
            ++routed_calls;if(m->unique_inputs)++unique_calls;
        }
        for(unsigned j=0;j<i;++j)CHECK(p[i].out!=p[j].out && p[i].out!=p[j].weights);
    }
    GO("mmq_group");
    if((inject_routed && p[0].plan.experts>1) || (inject_down && p[0].plan.unique_inputs))
        return LIE_BACKEND_FAILED;
    ++groups;if(n==2)++paired_groups;pack_families+=group.families;return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_routed(lie_glm53_gpu *g,const lie_glm53_routed_plan *plan,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *mid,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *gate,
    const lie_glm53_gpu_buffer *up,const lie_glm53_gpu_buffer *down,
    const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    CHECK(scope_active && plan && plan->tokens==block_tokens);
    CHECK(lie_glm53_routes_ticket_valid(g,ticket,g->routes_epoch,g->routes_buffer!=NULL));
    CHECK(plan->hidden==4096 && plan->ff==2048 && plan->experts==288 && plan->slots==8);
    CHECK(plan->tokens==g->routes_plan.tokens);
    lie_glm53_routed_plan p;
    CHECK(lie_glm53_routed_plan_make(block_tokens,4096,2048,288,8,&p,e)==LIE_OK);
    CHECK(scratch->bytes>=p.scratch_bytes && mid->bytes>=p.mid_bytes &&
        out->bytes>=p.output_bytes && x->bytes>=p.input_bytes);
    const lie_glm53_gpu_buffer *b[]={out,mid,scratch,x,gate,up,down,g->routes_buffer};
    for(unsigned i=0;i<8;++i)for(unsigned j=0;j<i;++j)CHECK(b[i]!=b[j]);
    WEIGHT(gate,16,4096,2048,288);WEIGHT(up,16,4096,2048,288);
    GO("compact_pair");if(inject_routed)return LIE_BACKEND_FAILED;
    WEIGHT(down,10,2048,4096,288);
    GO("compact_down");if(inject_down)return LIE_BACKEND_FAILED;
    ++compact_groups;routed_calls+=3;++unique_calls;return LIE_OK;
}
lie_status lie_glm53_gpu_matrix_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    uint32_t h,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e) {
    /* Any scalar matrix fallback in the candidate graph is a coverage error. */
    CHECK(0);return LIE_UNSUPPORTED;
}
lie_status lie_glm53_gpu_direct_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,
    const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e) {
    WEIGHT(w,type,k,m,1);
    CHECK(scope_active && !g->routes_buffer && t==block_tokens &&
        out->bytes>=(size_t)t*m*4 && x->bytes>=(size_t)t*k*4);
    CHECK((type==0 && k==4096 && m==288) || (type==8 && k==128 && m==8192));
    CHECK(w->bytes>=(size_t)m*k*(type==0?4u:34u)/((type==0)?1u:32u));
    CHECK(out!=w && out!=x);
    GO("direct_group");
    if(inject_direct==(type==0?2:1))return LIE_BACKEND_FAILED;
    if(type==0)++direct_router_calls;else ++direct_q8_calls;
    return LIE_OK;
}
lie_status lie_glm53_gpu_qwen_heads(lie_glm53_gpu *g,const lie_glm53_mmq_heads_plan *p,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,
    const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,lie_error *e) {
    WEIGHT(w,p->type,p->columns,p->rows,p->heads);
    CHECK(scope_active && !g->routes_buffer && p->type==8 && p->heads==64 && p->tokens==block_tokens);
    CHECK((p->columns==256 && p->rows==512) || (p->columns==512 && p->rows==256));
    CHECK(out->bytes>=p->output_bytes && x->bytes>=p->input_bytes &&
        w->bytes>=p->weight_bytes && scratch->bytes>=p->scratch_bytes);
    CHECK(out!=scratch && out!=x && out!=w);
    CHECK(p->input_token_floats==64*p->columns && p->output_token_floats==64*p->rows);
    CHECK(p->padded_columns==512 && p->packed_head_words==block_tokens*144u);
    GO("heads");
    if(inject_heads==(p->columns==256?1:2))return LIE_BACKEND_FAILED;
    if(p->columns==256)++heads_k_calls;else ++heads_v_calls;
    return LIE_OK;
}
lie_status lie_glm53_gpu_rms_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *w,uint32_t n,
    uint32_t t,lie_error *e) {
    CHECK(scope_active && t==block_tokens && out->bytes>=(size_t)t*n*4 && x->bytes>=(size_t)t*n*4);
    GO("rms");return LIE_OK;
}
lie_status lie_glm53_gpu_swiglu_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,lie_error *e) {
    CHECK(scope_active && n && out->bytes>=n*4ull && a->bytes>=n*4ull && b->bytes>=n*4ull);
    CHECK(n==block_tokens*12288 || n==block_tokens*2048 || n==block_tokens*8*2048);
    GO("swiglu");return LIE_OK;
}
lie_status lie_glm53_gpu_hc_batch(lie_glm53_gpu *g,uint32_t op,
    lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,
    const lie_glm53_gpu_buffer *b,const lie_glm53_gpu_buffer *c,uint32_t t,lie_error *e) {
    CHECK(scope_active && t==block_tokens && out!=a && out!=b && out!=c);
    CHECK(op==GLM_HC_EXPAND_BATCH || op==GLM_HC_REPEAT_BATCH || op==GLM_HC_LAST_MEAN);
    if(op==GLM_HC_EXPAND_BATCH) {
        if(inject_hc==3)return LIE_BACKEND_FAILED;
        ++hc_expand_calls;
    }
    GO("hc");return LIE_OK;
}
lie_status lie_glm53_gpu_bf16_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,
    uint32_t t,lie_error *e) {
    WEIGHT(w,30,k,m,1);
    CHECK(scope_active && !g->routes_buffer && t==block_tokens && out->bytes>=(size_t)t*m*4 &&
        x->bytes>=(size_t)t*k*4 && w->bytes==(size_t)m*k*2);
    CHECK(out!=w && out!=x);
    CHECK((k==16384 && m==24) || (k==4096 && (m==128 || m==32)) || (k==1536 && m==4096));
    GO("hc_mix");if(inject_hc==1)return LIE_BACKEND_FAILED;
    if(k==16384)++hc_mix_calls;else ++bf16_indexer_calls;
    return LIE_OK;
}
lie_status lie_glm53_gpu_bf16_matrix(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,
    uint32_t t,lie_error *e) {
    CHECK(LIE_GLM53_BF16_MATRIX && t>=32);++bf16_matrix_calls;
    return lie_glm53_gpu_bf16_batch(g,out,w,k,m,x,t,e);
}
lie_status lie_glm53_gpu_router_matrix(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,
    uint32_t t,lie_error *e) {
    CHECK(LIE_GLM53_ROUTER_MATRIX && k==4096 && m==288 && t>=32);
    ++router_matrix_calls;
    return lie_glm53_gpu_direct_batch(g,out,w,0,k,m,x,t,e);
}
lie_status lie_glm53_gpu_hc_pre_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *mix,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,uint32_t t,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && t==block_tokens);
    CHECK(out->bytes>=t*16384ull && split->bytes>=t*96ull && mix->bytes>=t*96ull &&
        residual->bytes>=t*65536ull && scale->bytes==12 && base->bytes==96);
    const lie_glm53_gpu_buffer *all[]={out,split,mix,residual,scale,base};
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<i;++j)CHECK(all[i]!=all[j]);
    GO("hc_pre");if(inject_hc==2)return LIE_BACKEND_FAILED;
    ++hc_pre_calls;return LIE_OK;
}
/* Mirror fused mHC projection binding and extents in the host-only graph
 * fixture; numerical arithmetic remains outside this test. */
lie_status lie_glm53_gpu_hc_fused_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,
    lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,
    uint32_t tokens,lie_error *e) {
    CHECK(scope_active && tokens==block_tokens && out->bytes>=(size_t)tokens*4096u*4u &&
        out!=split && out!=residual &&
        out!=fn && out!=scratch && split!=residual && fn->bytes==24u*16384u*2u &&
        scale->bytes==12 && base->bytes==96 && norm->bytes==4096u*4u);
    lie_status status=inventory_record(g,fn,30,16384,24,1,
        "lie_glm53_gpu_bf16_batch",e);
    if(status!=LIE_OK)return status;
    ++hc_mix_calls;++hc_pre_calls;
    status=graph_record("hc_fused_prefill");
    if(status==LIE_OK && (inject_hc==1 || inject_hc==2))
        return LIE_BACKEND_FAILED;
    return status;
}
lie_status lie_glm53_gpu_hc_apply_fused_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,
    const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *block,
    const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,
    const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,
    uint32_t tokens,lie_error *e) {
    if(!(scope_active && tokens==block_tokens && out->bytes>=(size_t)tokens*4096u*4u &&
        out!=split && out!=residual && out!=block && out!=fn &&
        block->bytes>=(size_t)tokens*4096u*4u &&
        fn->bytes==24u*16384u*2u && scale->bytes==12 && base->bytes==96 &&
        norm->bytes==4096u*4u))
        fprintf(stderr,"bad fused apply mock: scope=%d tokens=%u/%u out=%zu split=%zu residual=%zu block=%zu fn=%zu scale=%zu base=%zu norm=%zu\n",
            scope_active,tokens,block_tokens,out->bytes,split->bytes,residual->bytes,
            block->bytes,fn->bytes,scale->bytes,base->bytes,norm->bytes);
    CHECK(scope_active && tokens==block_tokens && out->bytes>=(size_t)tokens*4096u*4u &&
        out!=split && out!=residual && out!=block && out!=fn &&
        block->bytes>=(size_t)tokens*4096u*4u &&
        fn->bytes==24u*16384u*2u && scale->bytes==12 && base->bytes==96 &&
        norm->bytes==4096u*4u);
    lie_status status=inventory_record(g,fn,30,16384,24,1,
        "lie_glm53_gpu_bf16_batch",e);
    if(status!=LIE_OK)return status;
    ++hc_mix_calls;++hc_pre_calls;++hc_expand_calls;
    status=graph_record("hc_apply_fused_prefill");
    if(status==LIE_OK && inject_hc==3)return LIE_BACKEND_FAILED;
    return status;
}
lie_status lie_glm53_gpu_route_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,
    lie_glm53_gpu_buffer *weights,lie_glm53_gpu_buffer *fault,
    const lie_glm53_gpu_buffer *logits,const lie_glm53_gpu_buffer *bias,
    uint32_t t,lie_error *e) {
    CHECK(scope_active && t==block_tokens && ids->bytes>=t*32ull &&
        weights->bytes>=t*32ull && logits->bytes>=t*1152ull && fault->bytes==4);
    ++route_calls;GO("route");return LIE_OK;
}
lie_status lie_glm53_gpu_combine_batch(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *w,
    const lie_glm53_gpu_buffer *b,uint32_t t,lie_error *e) {
    CHECK(scope_active && t==block_tokens && a->bytes>=t*131072ull &&
        w->bytes>=t*32ull && out->bytes>=t*16384ull && b->bytes>=t*16384ull);
    GO("combine");return LIE_OK;
}
lie_status lie_glm53_gpu_kda_prefill(lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *b,
    lie_glm53_gpu_buffer *conv_history,lie_glm53_gpu_buffer *state_history,
    uint32_t heads,uint32_t t,lie_error *e) {
    unsigned i=kda_calls%34;CHECK(scope_active && heads==64 && t==block_tokens);
    CHECK(b[GLM_KDA_STATE]->bytes==64*128*128*4 && b[GLM_KDA_CONV]->bytes==9*8192*4);
    remember_state(&persistent.kda_state[i],b[GLM_KDA_STATE]);
    remember_state(&persistent.kda_conv[i],b[GLM_KDA_CONV]);
    ++kda_calls;if(cancel_on_kda)lie_glm53_session_cancel(active);
    GO("kda");return LIE_OK;
}
lie_status lie_glm53_gpu_kda_chunk(lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *b,
    lie_glm53_gpu_buffer *scratch,uint32_t heads,uint32_t t,lie_error *e) {
    CHECK(scope_active && !g->routes_buffer && inventory_prefill && t>=512 && t==block_tokens);
    lie_glm53_kda_chunk_plan plan;
    CHECK(lie_glm53_kda_chunk_make(heads,t,&plan,e)==LIE_OK);
    CHECK(scratch->bytes>=plan.workspace_bytes);
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)CHECK(scratch!=b[i]);
    ++kda_chunk_calls;
    if(inject_kda_chunk)return LIE_BACKEND_FAILED;
    return lie_glm53_gpu_kda_prefill(g,b,NULL,NULL,heads,t,e);
}
lie_status lie_glm53_gpu_kda_chunk_packed(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const *b,lie_glm53_gpu_buffer *scratch,
    lie_glm53_gpu_buffer *packed,uint32_t heads,uint32_t t,lie_error *e) {
    CHECK(packed && packed!=scratch && packed->bytes>=
        ((size_t)(t+15)/16)*(heads*128/32)*576);
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)CHECK(packed!=b[i]);
    return lie_glm53_gpu_kda_chunk(g,b,scratch,heads,t,e);
}
lie_status lie_glm53_gpu_dsa_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e) {
    unsigned i=dsa_calls%11;CHECK(scope_active && p==expected_position &&
        t==block_tokens && p+t<=cap && latent->bytes==cap*1024ull);
    CHECK(pool->bytes==(cap/4?cap/4:1)*256ull && tail->bytes==4096);
    CHECK(b[GB_SELECTED]->bytes>=t*2051ull*4);
    remember_state(&persistent.dsa_latent[i],latent);
    remember_state(&persistent.dsa_pool[i],pool);remember_state(&persistent.dsa_tail[i],tail);
    ++dsa_calls;GO("dsa");return LIE_OK;
}
lie_status lie_glm53_gpu_dsa_verify_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,
    lie_error *e) {
    return lie_glm53_gpu_dsa_batch(g,b,latent,pool,tail,tail_history,
        norm,bias,ape,p,t,cap,e);
}
lie_status lie_glm53_gpu_dsa_sparse_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e) {
    lie_glm53_latent_prefill_plan plan;
    CHECK(lie_glm53_latent_prefill_plan_make(p,t,cap,&plan,e)==LIE_OK);
    CHECK(t>16 && p+t>2048 && !g->routes_buffer);
    CHECK(b[GB_EXPERT]->bytes>=plan.workspace_bytes);
#if LIE_GLM53_PV_PRECOMPUTE_PROBS
    CHECK(plan.prob_offset>=plan.stats_offset+(size_t)plan.slice_tokens*64*2*4);
    CHECK(plan.workspace_bytes-plan.prob_offset==
        (size_t)plan.slice_tokens*64*plan.score_stride*2);
#endif
    ++sparse_calls;GO("sparse_prefill");
    if(inject_sparse)return LIE_BACKEND_FAILED;
    lie_status status=lie_glm53_gpu_dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,p,t,cap,e);
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
    if(status==LIE_OK)diagnostic_head=b[GB_HEADS];
#endif
    return status;
}
lie_status lie_glm53_gpu_dsa_mha_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,
    lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,
    lie_glm53_gpu_buffer *tail_history,
    const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,
    const lie_glm53_gpu_buffer *ape,const lie_glm53_gpu_buffer *wk,
    const lie_glm53_gpu_buffer *wv,uint32_t p,uint32_t t,uint32_t cap,lie_error *e) {
    CHECK(t>16 && t<=2048 && p<=2048-t && !g->routes_buffer);
    WEIGHT(wk,8,256,512,64);WEIGHT(wv,8,512,256,64);
    CHECK(b[GB_DSA_Q]->bytes>=(size_t)t*65536 && b[GB_HEADS]->bytes>=(size_t)t*65536);
    CHECK(b[GB_Q_LOW]->bytes>=(size_t)(p+t)*32768 &&
        b[GB_ATTENDED]->bytes>=(size_t)(p+t)*32768);
    CHECK(b[GB_EXPERT]->bytes>=16777216u+(size_t)(p+t)*65536);
    ++mha_calls;GO("dense_mha");
    if(inject_mha)return LIE_BACKEND_FAILED;
    return lie_glm53_gpu_dsa_batch(g,b,latent,pool,tail,tail_history,norm,bias,ape,p,t,cap,e);
}
static void reset_recording(uint32_t position) {
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
    diagnostic_head=NULL;
#endif
    inventory_reset();
    final_identity_action=final_identity_checks=0;
    decode_groups=decode_resets=0;
    decode_heads_k=decode_heads_v=scalar_heads=0;inject_decode_heads=0;
    decode_lowrank_calls=scalar_lowrank_calls=inject_lowrank=0;
    decode_kda_calls=decode_dsa_calls=decode_pool_calls=decode_index_calls=decode_attention_calls=0;
    decode_split_attention_calls=0;
    scalar_index_calls=0;inject_decode_index=0;
    inject_decode=late_cancel=failed_read=failed_drain=0;
    graph_calls=blocks=block_tokens=kda_calls=dsa_calls=route_calls=routed_calls=unique_calls=head_calls=0;
    kda_chunk_calls=0;inject_kda_chunk=0;
    fault_reads=logit_reads=writes=scope_begins=scope_ends=0;
    map_begins=map_ends=groups=paired_groups=pack_families=0;
    dense_pairs=dense_calls=0;
    compact_groups=0;
    heads_k_calls=heads_v_calls=0;
    mha_calls=0;inject_mha=0;
    sparse_calls=0;inject_sparse=0;
    hc_mix_calls=hc_pre_calls=hc_expand_calls=0;
    bf16_matrix_calls=0;
    router_matrix_calls=0;
    hc_decode_calls=hc_fused_decode_calls=inject_hc_decode=0;
    bf16_indexer_calls=0;
    direct_q8_calls=direct_router_calls=0;
    expected_position=position;inject_call=injected_fault=nonfinite=cancel_on_kda=inject_second_block=0;
    inject_routed=inject_down=inject_heads=0;
    inject_hc=0;
    inject_direct=inject_dense=0;
    memset(&persistent,0,sizeof(persistent));
}
static void resume_recording(uint32_t position) {
    state_bindings saved=persistent;
    reset_recording(position);persistent=saved;
}
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_PREFILL_CHUNK4096
static size_t regular_allocated_bytes(void) {
    size_t total=0;
    for(lie_glm53_gpu_buffer *b=fixture_gpu->buffers;b;b=b->next)
        if(!b->mapped_host)total+=b->bytes;
    return total;
}
#endif
int main(int argc,char **argv) {
    CHECK(argc==2);lie_error e={{0}};lie_gguf_catalog *catalog=NULL;lie_glm53_model *model=NULL;
    CHECK(lie_gguf_catalog_open(argv[1],&catalog,&e)==LIE_OK);
    CHECK(lie_glm53_model_admit(&catalog,&model,&e)==LIE_OK);
    inventory_catalog=lie_glm53_model_catalog(model);
    lie_glm53_session *s=NULL;
#if LIE_GLM53_BATCH_PREFILL && LIE_GLM53_PREFILL_CHUNK4096
    /* Verify the session allocator follows the requested chunk capacity. The
     * difference must equal the independent batch-plan geometry delta. */
    size_t bytes2048,bytes4096;
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,8192,2048,&s,&e)==LIE_OK);
    bytes2048=regular_allocated_bytes();CHECK(lie_glm53_session_close(&s,&e)==LIE_OK);
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,8192,4096,&s,&e)==LIE_OK);
    bytes4096=regular_allocated_bytes();CHECK(lie_glm53_session_close(&s,&e)==LIE_OK);
    lie_glm53_batch_plan p2048,p4096;
    CHECK(lie_glm53_batch_plan_make_for_prefill(8192,2048,&p2048,&e)==LIE_OK);
    CHECK(lie_glm53_batch_plan_make_for_prefill(8192,4096,&p4096,&e)==LIE_OK);
    CHECK(bytes4096-bytes2048==p4096.total_bytes-p2048.total_bytes);
#endif
    mode=0;
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,8192,2048,&s,&e)==LIE_OK);active=s;
    float *output=malloc(154880*sizeof(float));CHECK(output);
    int32_t *tokens=calloc(4099,sizeof(int32_t));CHECK(tokens);
    reset_recording(0);unsigned handles=live_handles;
    tokens[4098]=154880;output[0]=-123;
    CHECK(lie_glm53_session_prefill(s,tokens,4099,output,154880,&e)==LIE_INVALID);
    CHECK(!graph_calls && !writes && !blocks && output[0]==-123 && !lie_glm53_session_position(s));
    tokens[4098]=0;
    lie_status observed=lie_glm53_session_prefill(s,tokens,4099,output,154880,&e);
    if(observed!=LIE_OK)fprintf(stderr,"Mock graph returned %d: %s; hc mix/pre/expand=%u/%u/%u\n",
        observed,e.message,hc_mix_calls,hc_pre_calls,hc_expand_calls);
    CHECK(observed==LIE_OK);
    inventory_complete(3,1);
    CHECK(blocks==3 && block_tokens==3 && kda_calls==34*3 && dsa_calls==11*3);
    CHECK(kda_chunk_calls==(LIE_GLM53_KYOJIN_KDA?68u:0u));
    CHECK(heads_k_calls==11*2 && heads_v_calls==11*2 && mha_calls==11);
    CHECK(sparse_calls==11);
    CHECK(hc_mix_calls==90*3 && hc_pre_calls==90*3 && hc_expand_calls==90*3);
    CHECK(bf16_indexer_calls==22+44+44);
    CHECK(bf16_matrix_calls==(LIE_GLM53_BF16_MATRIX?
        (LIE_GLM53_HC_FUSED_PREFILL?66u:246u):0u));
    CHECK(router_matrix_calls==(LIE_GLM53_ROUTER_MATRIX?84u:0u));
    CHECK(!direct_q8_calls && direct_router_calls==42*3 && dense_pairs==45*3);
    CHECK(route_calls==42*3 && routed_calls==42*3*3 && unique_calls==42*3);
    CHECK(map_begins==42*3 && map_ends==42*3 && groups==34*3 &&
        paired_groups==34*3 && pack_families==34*3 && compact_groups==42*3);
    CHECK(head_calls==1 && fault_reads==3 && logit_reads==1 && writes==6);
    CHECK(scope_begins==3 && scope_ends==3 && !scope_active);
    CHECK(lie_glm53_session_position(s)==4099 && output[0]==17 && live_handles==handles);
    resume_recording(4099);
    CHECK(lie_glm53_session_prefill(s,tokens,7,output,154880,&e)==LIE_OK);
    inventory_complete(1,1);
    CHECK(blocks==1 && kda_calls==34 && dsa_calls==11 && head_calls==1 &&
        lie_glm53_session_position(s)==4106 && live_handles==handles);
    CHECK(!kda_chunk_calls);
    CHECK(heads_k_calls==11 && heads_v_calls==11);
    CHECK(hc_mix_calls==90 && hc_pre_calls==90 && hc_expand_calls==90);
    CHECK(bf16_indexer_calls==44);
    CHECK(!bf16_matrix_calls);
    CHECK(!router_matrix_calls);
    CHECK(!direct_q8_calls && direct_router_calls==42 && dense_pairs==45);
    /* Whole-input validation precedes all transfer/state calls. */
    tokens[2]=154880;reset_recording(4106);output[0]=-123;
    CHECK(lie_glm53_session_prefill(s,tokens,3,output,154880,&e)==LIE_INVALID);
    CHECK(!graph_calls && output[0]==-123 && lie_glm53_session_position(s)==4106);
    tokens[2]=0;
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    /* An irregular chunk can straddle the dense/sparse boundary. The
     * diagnostic must ignore unset thresholds in its dense-window prefix. */
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,4096,2048,&s,&e)==LIE_OK);active=s;
    reset_recording(0);unsigned boundary_handles=live_handles;
    CHECK(lie_glm53_session_prefill(s,tokens,2040,output,154880,&e)==LIE_OK);
    resume_recording(2040);
    CHECK(lie_glm53_session_prefill(s,tokens,32,output,154880,&e)==LIE_OK);
    CHECK(lie_glm53_session_position(s)==2072 && sparse_calls==11 &&
        live_handles==boundary_handles);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    /* Keep every captured recurrent/conv/latent/pool/tail binding across phase
     * changes, including the dense/indexed boundary and a one-token prefill.
     * These are actual C17 invocations with mocked numerical bodies. */
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,4099,2048,&s,&e)==LIE_OK);active=s;
    reset_recording(0);unsigned phase_handles=live_handles,phase_allocations=allocations;
    const unsigned steps[][3]={
        {LIE_GLM53_PREFILL,2047,2047},{LIE_GLM53_DECODE,1,2048},
        {LIE_GLM53_PREFILL,1,2049},{LIE_GLM53_DECODE,1,2050},
        {LIE_GLM53_PREFILL,2,2052},{LIE_GLM53_PREFILL,2047,4099}
    };
    for(unsigned step=0;step<sizeof(steps)/sizeof(steps[0]);++step) {
        uint32_t position=lie_glm53_session_position(s);
        if(step)resume_recording(position);
        int prefill=steps[step][0]==LIE_GLM53_PREFILL;
        lie_status step_status=prefill?
            lie_glm53_session_prefill(s,tokens,steps[step][1],output,154880,&e):
            lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e);
        if(step_status!=LIE_OK)
            fprintf(stderr,"Phase step %u returned %u: %s\n",step,(unsigned)step_status,e.message);
        CHECK(step_status==LIE_OK);
        CHECK(lie_glm53_session_position(s)==steps[step][2]);
        inventory_complete(1,1);
        if(!step)distinct_layer_states();
        CHECK(!scope_active && scope_begins==1 && scope_ends==1);
        CHECK(fault_reads==1 && logit_reads==1 && live_handles==phase_handles && allocations==phase_allocations);
        if(prefill) {
            CHECK(router_matrix_calls==((LIE_GLM53_ROUTER_MATRIX && steps[step][1]>=32)?42u:0u));
            CHECK(bf16_matrix_calls==((LIE_GLM53_BF16_MATRIX && steps[step][1]>=32)?
                ((steps[step][2]>2048?134u:112u)-
                 (LIE_GLM53_HC_FUSED_PREFILL?90u:0u)):0u));
            CHECK(kda_chunk_calls==((LIE_GLM53_KYOJIN_KDA && steps[step][1]>=512)?34u:0u));
            CHECK(!hc_decode_calls);
            CHECK(blocks==1 && block_tokens==steps[step][1] && kda_calls==34 && dsa_calls==11);
            CHECK(!decode_groups && !decode_resets && !decode_kda_calls && !decode_dsa_calls);
            CHECK(!decode_heads_k && !decode_heads_v && !scalar_heads);
            CHECK(!decode_lowrank_calls && !scalar_lowrank_calls);
            CHECK(bf16_indexer_calls==(steps[step][2]>2048?44u:22u));
        } else {
            CHECK(!router_matrix_calls);
            CHECK(!bf16_matrix_calls);
            CHECK(!kda_chunk_calls);
            CHECK(hc_decode_calls==90);
            CHECK(hc_fused_decode_calls==(LIE_GLM53_HC_FUSED_DECODE?90u:0u));
            CHECK(!blocks && !kda_calls && !dsa_calls && !map_begins && !map_ends);
            CHECK(decode_kda_calls==34 && decode_dsa_calls==11 && decode_pool_calls==11 &&
                decode_index_calls==11 && !scalar_index_calls && decode_attention_calls==11);
            CHECK(decode_split_attention_calls==(LIE_GLM53_DSA_DECODE_SPLIT?11u:0u));
            CHECK(decode_groups==42 && decode_resets==1);
            CHECK(decode_heads_k==11 && decode_heads_v==11 && !scalar_heads);
            CHECK(decode_lowrank_calls==68 && !scalar_lowrank_calls);
        }
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==17.0f);
        fprintf(stderr,"Shared frontier: %s count%u position%u; fixed KDA/DSA handles\n",
            prefill?"PREFILL":"DECODE",steps[step][1],steps[step][2]);
    }
    unsigned completed_calls=graph_calls;
    for(unsigned i=0;i<154880;++i)output[i]=-123;
    CHECK(lie_glm53_session_prefill(s,tokens,1,output,154880,&e)==LIE_RESOURCE_LIMIT);
    CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_RESOURCE_LIMIT);
    CHECK(graph_calls==completed_calls && lie_glm53_session_position(s)==4099 &&
        live_handles==phase_handles && allocations==phase_allocations);
    for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    if(LIE_GLM53_KYOJIN_KDA) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,4096,2048,&s,&e)==LIE_OK);active=s;
        reset_recording(0);inject_kda_chunk=1;
        for(unsigned i=0;i<154880;++i)output[i]=-123;
        CHECK(lie_glm53_session_prefill(s,tokens,2048,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(kda_chunk_calls==1 && !scope_active && scope_begins==1 && scope_ends==1);
        CHECK(!fault_reads && !logit_reads && !lie_glm53_session_position(s));
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
        CHECK(lie_glm53_session_prefill(s,tokens,1,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* The new decode selector entry must still drain/poison without publishing
     * a partially changed indexed frontier after a completed 2048 prefill. */
    CHECK(lie_glm53_session_open_with_prefill_chunk(model,4096,2048,&s,&e)==LIE_OK);active=s;
    reset_recording(0);
    CHECK(lie_glm53_session_prefill(s,tokens,2048,output,154880,&e)==LIE_OK);
    resume_recording(2048);inject_decode_index=1;
    for(unsigned i=0;i<154880;++i)output[i]=-123;
    CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_BACKEND_FAILED);
    CHECK(decode_index_calls==1 && !scalar_index_calls && !decode_attention_calls);
    CHECK(scope_begins==1 && scope_ends==1 && !scope_active && !fault_reads && !logit_reads);
    CHECK(lie_glm53_session_position(s)==2048);
    for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
    CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_BACKEND_FAILED);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    /* Refuse either mHC branch without publishing partially advanced state. */
    for(unsigned stop=1;stop<=2;++stop) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,4096,2048,&s,&e)==LIE_OK);active=s;
        reset_recording(0);
        CHECK(lie_glm53_session_prefill(s,tokens,2048,output,154880,&e)==LIE_OK);
        resume_recording(2048);inject_hc_decode=stop;
        for(unsigned i=0;i<154880;++i)output[i]=-123;
        CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(hc_decode_calls==stop && !scope_active && scope_begins==1 && scope_ends==1);
        CHECK(!fault_reads && !logit_reads && lie_glm53_session_position(s)==2048);
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
        CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* Equal-size weight swaps used to pass dimension/call-count checks.
     * Mutate only fake view metadata, then execute the actual C17 graph.
     * Verify exact role/layer refusal, draining and atomic public failure. */
    const char *const swapped[][2]={
        {"blk.0.kda_q.weight","blk.0.kda_k.weight"},
        {"blk.0.kda_q.weight","blk.1.kda_q.weight"},
        {"blk.0.kda_f_b.weight","blk.0.kda_g_b.weight"}
    };
    for(unsigned phase=0;phase<2;++phase)for(unsigned pair=0;pair<3;++pair) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,8,8,&s,&e)==LIE_OK);active=s;
        reset_recording(0);unsigned before=live_handles,before_allocations=allocations;
        lie_glm53_gpu_buffer *a=fixture_weight(swapped[pair][0]),*b=fixture_weight(swapped[pair][1]);
        CHECK(a!=b && a->bytes==b->bytes && a->mapped_offset!=b->mapped_offset);
        size_t offset=a->mapped_offset;a->mapped_offset=b->mapped_offset;b->mapped_offset=offset;
        for(unsigned i=0;i<154880;++i)output[i]=-123;
        lie_status status=phase?lie_glm53_session_prefill(s,tokens,1,output,154880,&e):
            lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e);
        CHECK(status==LIE_BACKEND_FAILED && projection_failures==1);
        CHECK(strstr(e.message,"Unexpected mock projection binding"));
        CHECK(!scope_active && scope_begins==1 && scope_ends==1);
        CHECK(!fault_reads && !logit_reads && !lie_glm53_session_position(s));
        CHECK(live_handles==before && allocations==before_allocations);
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
        CHECK(lie_glm53_session_prefill(s,tokens,1,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e)==LIE_BACKEND_FAILED);
        fprintf(stderr,"Equal-shape catalog swap refused: %s %s / %s\n",
            phase?"PREFILL":"DECODE",swapped[pair][0],swapped[pair][1]);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* Final publication gate: actual owner C17 prefill/decode paths, with
     * a concurrent cancel or identity failure after staging is complete.
     * The multiblock suffix must retain its entire public frontier/output. */
    for(unsigned phase=0;phase<2;++phase)for(unsigned action=1;action<=2;++action) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,8192,2048,&s,&e)==LIE_OK);active=s;
        reset_recording(0);unsigned before=live_handles;
        final_identity_action=action;
        for(unsigned i=0;i<154880;++i)output[i]=-123;
        fprintf(stderr,"Final publication gate: %s / %s\n",
            phase?"PREFILL":"DECODE",action==1?"concurrent cancel":"identity failure");
        lie_status status=phase?
            lie_glm53_session_prefill(s,tokens,4099,output,154880,&e):
            lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,0,output,154880,&e);
        CHECK(final_identity_checks==1 && !final_identity_action && logit_reads==1);
        CHECK(status==(action==1?LIE_CANCELLED:LIE_INVALID));
        CHECK(!scope_active && scope_begins==scope_ends && live_handles==before);
        CHECK(scope_begins==(phase?3u:1u) && fault_reads==(phase?3u:1u));
        CHECK(!lie_glm53_session_position(s));
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==-123);
        CHECK(lie_glm53_session_prefill(s,tokens,1,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,
            0,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* Real C17 decode graph, mocked operators: no route D2H, one completed
     * fault/logit boundary, same handles, failures publish no partial output. */
    for(unsigned failure=0;failure<12;++failure) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,8,8,&s,&e)==LIE_OK);active=s;
        reset_recording(0);unsigned before=live_handles;
        for(unsigned i=0;i<154880;++i)output[i]=-123;
        if(failure==1)inject_decode=1;
        if(failure==2)injected_fault=1;
        if(failure==3)nonfinite=1;
        if(failure==4)late_cancel=1;
        if(failure==5)failed_read=1;
        if(failure==6)inject_decode=2;
        if(failure==7)failed_drain=1;
        if(failure>=8 && failure<10)inject_decode_heads=(int)(failure-7);
        if(failure>=10)inject_lowrank=failure-9;
        lie_status status=lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,
            0,output,154880,&e);
        CHECK(status==(failure==0?LIE_OK:(failure==4 || failure==6)?LIE_CANCELLED:LIE_BACKEND_FAILED));
        CHECK(scope_begins==1 && scope_ends==1 && !scope_active &&
            live_handles==before && !writes && !map_begins && !map_ends);
        CHECK(decode_resets==1 && decode_groups==(failure>=8?0u:(failure==1 || failure==6)?1u:42u));
        CHECK(fault_reads==((failure==1 || failure==6 || failure==7 || failure>=8)?0u:1u));
        CHECK(logit_reads==((failure==1 || failure==2 || failure==6 || failure==7 || failure>=8)?0u:1u));
        CHECK(!scalar_heads);
        CHECK(!scalar_index_calls);
        if(failure>=10)CHECK(!decode_heads_k && !decode_heads_v);
        else if(failure>=8)CHECK(decode_heads_k==1 && decode_heads_v==(failure==9?1u:0u));
        else CHECK(decode_heads_k==((failure==1 || failure==6)?1u:11u) &&
            decode_heads_v==decode_heads_k);
        CHECK(!scalar_lowrank_calls);
        CHECK(decode_lowrank_calls==(failure>=10?failure-9:
            (failure==1 || failure==6 || failure>=8)?6u:68u));
        for(unsigned i=0;i<154880;++i)CHECK(output[i]==(failure==0?17.0f:-123.0f));
        CHECK(lie_glm53_session_position(s)==(failure==0?1u:0u));
        if(!failure)inventory_complete(1,1);
        if(failure)CHECK(lie_glm53_session_step_phase(s,LIE_GLM53_DECODE,
            0,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* Selected failures after admission must drain and poison without exposing
     * the staging logits or partially advancing the public frontier. */
    for(unsigned failure=0;failure<17;++failure) {
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,8192,2048,&s,&e)==LIE_OK);active=s;reset_recording(0);
        if(failure==0)inject_call=40;
        if(failure==1)injected_fault=1;
        if(failure==2)nonfinite=1;
        if(failure==3)cancel_on_kda=1;
        if(failure==4)inject_second_block=1;
        if(failure==5)inject_routed=1;
        if(failure==6)inject_down=1;
        if(failure==7)inject_heads=1;
        if(failure==8)inject_heads=2;
        if(failure>=9 && failure<12)inject_hc=(int)(failure-8);
        if(failure==12)inject_dense=1;
        if(failure==13)inject_direct=2;
        if(failure==14)inject_dense=2;
        if(failure==15)inject_mha=1;
        if(failure==16)inject_sparse=1;
        output[0]=-123;
        lie_status status=lie_glm53_session_prefill(s,tokens,4099,output,154880,&e);
        CHECK(status==(failure==3?LIE_CANCELLED:LIE_BACKEND_FAILED));
        CHECK(output[0]==-123 && !lie_glm53_session_position(s) && !scope_active);
        CHECK(scope_begins==scope_ends);
        if(failure==4)CHECK(blocks==2 && fault_reads==1 && !logit_reads);
        if(failure==16)CHECK(blocks==2 && sparse_calls==1 && mha_calls==11 &&
            fault_reads==1 && !logit_reads);
        CHECK(lie_glm53_session_prefill(s,tokens,1,output,154880,&e)==LIE_BACKEND_FAILED);
        CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !live_handles);
    }
    /* Every new workspace allocation failure retires all preceding handles. */
    fail_after=0;allocations=0;CHECK(lie_glm53_session_open_with_prefill_chunk(model,8,8,&s,&e)==LIE_OK);
    unsigned last=allocations;CHECK(lie_glm53_session_close(&s,&e)==LIE_OK);
    for(unsigned i=last-GB_BUFFERS+1;i<=last;++i) {
        allocations=0;fail_after=i;
        CHECK(lie_glm53_session_open_with_prefill_chunk(model,8,8,&s,&e)==LIE_RESOURCE_LIMIT && !s && !live_handles);
    }
    free(output);free(tokens);lie_glm53_model_close(&model);
    printf("CPU Flash batch graph fixture: %u checks pass; no GPU or numerical forward\n",checks);
    return 0;
}
