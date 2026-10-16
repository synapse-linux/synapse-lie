/* SPDX-License-Identifier: MIT */
/* CPU lifecycle fixture: fake GPU admission, every numerical call unsupported.
 * No original weights, GPU access, arithmetic or CPU model forward. */
#include "lie/glm53_session.h"
#include "../src/models/glm53/gpu_internal.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#ifndef GLM_BATCH_RECORD
static unsigned mapping_close_fault, mapping_fd_fault;
int __real_munmap(void *,size_t);
int __wrap_munmap(void *p,size_t bytes) {
    if(mapping_close_fault){--mapping_close_fault;errno=EBUSY;return -1;}
    return __real_munmap(p,bytes);
}
int __real_close(int);
int __wrap_close(int fd) {
    int rc=__real_close(fd);
    if(mapping_fd_fault){--mapping_fd_fault;errno=EIO;return -1;}
    return rc;
}
#endif
#ifndef LIE_GLM53_GPU_SCOPES
#define LIE_GLM53_GPU_SCOPES 0
#endif
#ifndef LIE_GLM53_GPU_SCOPES_PREFILL
#define LIE_GLM53_GPU_SCOPES_PREFILL LIE_GLM53_GPU_SCOPES
#endif
static unsigned checks,numeric_calls,live_handles,allocations,fail_after;
static int mode;
static unsigned close_failures;
static unsigned scope_begins,scope_ends,scope_active;
struct lie_glm53_gpu_buffer {
    struct lie_glm53_gpu_buffer *next;
    size_t bytes,mapped_offset;
    const void *mapped_host; /* Metadata only; never dereference the fixture. */
};
struct lie_glm53_gpu {
    lie_glm53_gpu_buffer *buffers,*routes_buffer;
    lie_glm53_mmq_routes routes_plan;
    uint64_t routes_epoch;
    const void *mapped_host;
};
#ifdef GLM_BATCH_RECORD
static lie_glm53_gpu *fixture_gpu;
#endif
#define CHECK(x) do{if(!(x)){fprintf(stderr,"Check failed %d: %s\n",__LINE__,#x);exit(1);}++checks;}while(0)
lie_status lie_glm53_gpu_open(lie_glm53_gpu **out,lie_error *e) {
    *out=NULL;if(mode==1)return LIE_BACKEND_FAILED;*out=calloc(1,sizeof(**out));
#ifdef GLM_BATCH_RECORD
    fixture_gpu=*out;
#endif
    return *out?LIE_OK:LIE_RESOURCE_LIMIT;
}
lie_status lie_glm53_gpu_close(lie_glm53_gpu **out,lie_error *e) {
    if(!out || !*out)return LIE_OK;
    if(close_failures){--close_failures;if(e)snprintf(e->message,sizeof(e->message),"GPU close fault");return LIE_BACKEND_FAILED;}
#ifdef GLM_BATCH_RECORD
    CHECK(!(*out)->routes_buffer);
    if(fixture_gpu==*out)fixture_gpu=NULL;
#endif
    while((*out)->buffers){lie_glm53_gpu_buffer *b=(*out)->buffers;(*out)->buffers=b->next;free(b);--live_handles;}
    free(*out);*out=NULL;return LIE_OK;
}
lie_status lie_glm53_gpu_scope_begin(lie_glm53_gpu *g,lie_error *e) {
    (void)g;(void)e;CHECK(!scope_active);++scope_begins;scope_active=1;return LIE_OK;
}
lie_status lie_glm53_gpu_scope_end(lie_glm53_gpu *g,lie_error *e) {
    (void)e;CHECK(scope_active);++scope_ends;scope_active=0;g->routes_buffer=NULL;
#ifdef GLM_BATCH_RECORD
    return graph_scope_status();
#else
    return LIE_OK;
#endif
}
static lie_status handle(lie_glm53_gpu *g,lie_glm53_gpu_buffer **out) {
    *out=NULL;++allocations;if(fail_after && allocations==fail_after)return LIE_RESOURCE_LIMIT;
    lie_glm53_gpu_buffer *b=calloc(1,sizeof(*b));if(!b)return LIE_RESOURCE_LIMIT;
    b->next=g->buffers;g->buffers=b;*out=b;++live_handles;return LIE_OK;
}
lie_status lie_glm53_gpu_alloc(lie_glm53_gpu *g,size_t bytes,lie_glm53_gpu_buffer **out,lie_error *e) {
    lie_status status=handle(g,out);if(status==LIE_OK)(*out)->bytes=bytes;return status;
}
lie_status lie_glm53_gpu_register(lie_glm53_gpu *g,const void *host,size_t bytes,lie_glm53_gpu_buffer **out,lie_error *e) {
    *out=NULL;
    lie_status status=mode==2?LIE_RESOURCE_LIMIT:lie_glm53_gpu_alloc(g,bytes,out,e);
    if(status==LIE_OK){(*out)->mapped_host=host;g->mapped_host=host;}
    return status;
}
lie_status lie_glm53_gpu_view(lie_glm53_gpu *g,lie_glm53_gpu_buffer *base,size_t offset,size_t bytes,lie_glm53_gpu_buffer **out,lie_error *e) {
    lie_status status=lie_glm53_gpu_alloc(g,bytes,out,e);
    if(status==LIE_OK && base) {
        (*out)->mapped_host=base->mapped_host;
        (*out)->mapped_offset=base->mapped_offset+offset;
    }
    return status;
}
#if !LIE_GLM53_BATCH_PREFILL
/* The non-batched lifetime fixture never executes model work; these buffer
 * operations are only linked by predictor MTP helpers and stay unsupported. */
lie_status lie_glm53_gpu_write(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const void *src,size_t bytes,lie_error *e) {
    (void)g;(void)out;(void)src;(void)bytes;(void)e;return LIE_UNSUPPORTED;
}
lie_status lie_glm53_gpu_copy(lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,
    const lie_glm53_gpu_buffer *src,size_t bytes,lie_error *e) {
    (void)g;(void)out;(void)src;(void)bytes;(void)e;return LIE_UNSUPPORTED;
}
#endif
#ifdef GLM_BATCH_RECORD
#define STUB_RESULT(name) graph_record(#name)
#else
#define STUB_RESULT(name) LIE_UNSUPPORTED
#endif
#define STUB(name,...) lie_status name(__VA_ARGS__) {++numeric_calls;return STUB_RESULT(name);}
STUB(lie_glm53_gpu_concat,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,lie_error *e)
STUB(lie_glm53_gpu_round_half,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,uint32_t n,lie_error *e)
#if LIE_GLM53_BATCH_PREFILL
STUB(lie_glm53_gpu_concat_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_shift_hidden,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,lie_glm53_gpu_buffer *carry,lie_glm53_gpu_buffer *pending,uint32_t n,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_dsa_cache_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e)
#endif
#ifndef GLM_BATCH_RECORD
STUB(lie_glm53_gpu_embedding,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t width,uint32_t vocab,uint32_t token,lie_error *e)
STUB(lie_glm53_gpu_matvec,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,int round,lie_error *e)
STUB(lie_glm53_gpu_hc_decode,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,lie_error *e)
STUB(lie_glm53_gpu_qwen_matvec,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t banks,uint32_t bank,const lie_glm53_gpu_buffer *x,uint32_t rows,lie_error *e)
STUB(lie_glm53_gpu_qwen_matvecs,lie_glm53_gpu *g,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e)
STUB(lie_glm53_gpu_qwen_matvecs_decode,lie_glm53_gpu *g,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,uint32_t k,const lie_glm53_qwen_projection *p,uint32_t count,lie_error *e)
#endif
STUB(lie_glm53_gpu_rms,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *w,uint32_t n,float eps,lie_error *e)
STUB(lie_glm53_gpu_swiglu,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *y,uint32_t n,float limit,lie_error *e)
STUB(lie_glm53_gpu_add,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *y,uint32_t n,float scale,lie_error *e)
STUB(lie_glm53_gpu_hc_split,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,lie_error *e)
#ifndef GLM_BATCH_RECORD
STUB(lie_glm53_gpu_hc_fused_decode,lie_glm53_gpu *g,lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,lie_error *e)
#endif
#ifndef GLM_BATCH_RECORD
STUB(lie_glm53_gpu_hc_split_collapse_decode,lie_glm53_gpu *g,lie_glm53_gpu_buffer *collapsed,lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *mix,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,lie_error *e)
#endif
STUB(lie_glm53_gpu_hc_collapse,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *split,uint32_t n,int mean,lie_error *e)
STUB(lie_glm53_gpu_hc_expand,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *res,const lie_glm53_gpu_buffer *split,uint32_t n,lie_error *e)
STUB(lie_glm53_gpu_hc_repeat,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,uint32_t n,lie_error *e)
STUB(lie_glm53_gpu_route,lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *weights,const lie_glm53_gpu_buffer *logits,const lie_glm53_gpu_buffer *bias,lie_error *e)
#ifndef GLM_BATCH_RECORD
STUB(lie_glm53_gpu_project_heads,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t heads,const lie_glm53_gpu_buffer *x,lie_error *e)
STUB(lie_glm53_gpu_store_latent,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *x,uint32_t pos,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_pool,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,lie_glm53_gpu_buffer *tail,const lie_glm53_gpu_buffer *raw,const lie_glm53_gpu_buffer *gate,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t pos,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_index,lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *weights,uint32_t visible,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_index_decode,lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *scores,const lie_glm53_gpu_buffer *pool,const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *weights,uint32_t visible,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_latent_attention,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *cache,const lie_glm53_gpu_buffer *ids,uint32_t visible,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_latent_attention_split,lie_glm53_gpu *g,lie_glm53_gpu_buffer *o,const lie_glm53_gpu_buffer *q,const lie_glm53_gpu_buffer *cache,const lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *scratch,uint32_t visible,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_kda,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *buffers,uint32_t heads,lie_error *e)
STUB(lie_glm53_gpu_argmax,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,uint32_t width,uint32_t rows,lie_error *e)
STUB(lie_glm53_gpu_read,lie_glm53_gpu *g,const lie_glm53_gpu_buffer *x,void *data,size_t n,lie_error *e)
#endif
STUB(lie_glm53_gpu_read_deferred,lie_glm53_gpu *g,const lie_glm53_gpu_buffer *x,void *data,size_t n,lie_error *e)
#if LIE_GLM53_BATCH_PREFILL && !defined(GLM_BATCH_RECORD)
STUB(lie_glm53_gpu_copy,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,size_t n,lie_error *e)
STUB(lie_glm53_gpu_qwen_decode_experts,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *shared,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *ids,const lie_glm53_gpu_buffer *rw,const lie_glm53_gpu_buffer *const w[3],lie_error *e)
STUB(lie_glm53_gpu_qwen_decode_heads,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,uint32_t k,uint32_t m,lie_error *e)
STUB(lie_glm53_gpu_write,lie_glm53_gpu *g,lie_glm53_gpu_buffer *x,const void *data,size_t n,lie_error *e)
STUB(lie_glm53_gpu_qwen_mmq,lie_glm53_gpu *g,const lie_glm53_mmq_plan *p,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *ids,lie_error *e)
STUB(lie_glm53_gpu_qwen_heads,lie_glm53_gpu *g,const lie_glm53_mmq_heads_plan *p,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,lie_error *e)
STUB(lie_glm53_gpu_qwen_mmq_group,lie_glm53_gpu *g,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,const lie_glm53_mmq_projection *p,uint32_t n,const lie_glm53_gpu_routes_ticket *ticket,lie_error *e)
STUB(lie_glm53_gpu_qwen_routed,lie_glm53_gpu *g,const lie_glm53_routed_plan *p,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *mid,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *gate,const lie_glm53_gpu_buffer *up,const lie_glm53_gpu_buffer *down,const lie_glm53_gpu_routes_ticket *ticket,lie_error *e)
STUB(lie_glm53_gpu_qwen_dense,lie_glm53_gpu *g,const lie_glm53_dense_plan *p,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *x,const lie_glm53_dense_projection *group,uint32_t count,lie_error *e)
#if LIE_GLM53_Q8_RECON_HGEMM
STUB(lie_glm53_gpu_q8_reconstruct,lie_glm53_gpu *g,const lie_glm53_q8_recon_plan *p,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *x,lie_glm53_gpu_buffer *workspace,lie_error *e)
#endif
STUB(lie_glm53_gpu_routes_begin,lie_glm53_gpu *g,lie_glm53_gpu_buffer *maps,const lie_glm53_gpu_buffer *ids,uint32_t t,uint32_t ex,uint32_t u,lie_glm53_gpu_routes_ticket *ticket,lie_error *e)
STUB(lie_glm53_gpu_routes_end,lie_glm53_gpu *g,const lie_glm53_gpu_routes_ticket *ticket,lie_error *e)
STUB(lie_glm53_gpu_matrix_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,uint32_t heads,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_direct_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t type,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_embedding_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *ids,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_rms_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *w,uint32_t n,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_swiglu_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,uint32_t n,lie_error *e)
STUB(lie_glm53_gpu_hc_batch,lie_glm53_gpu *g,uint32_t op,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b,const lie_glm53_gpu_buffer *c,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_bf16_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_bf16_matrix,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_router_matrix,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *w,uint32_t k,uint32_t m,const lie_glm53_gpu_buffer *x,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_hc_pre_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *mix,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_hc_fused_prefill,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,lie_glm53_gpu_buffer *scratch,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_hc_apply_fused_prefill,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,lie_glm53_gpu_buffer *split,const lie_glm53_gpu_buffer *residual,const lie_glm53_gpu_buffer *block,const lie_glm53_gpu_buffer *fn,const lie_glm53_gpu_buffer *scale,const lie_glm53_gpu_buffer *base,const lie_glm53_gpu_buffer *norm,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_route_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *ids,lie_glm53_gpu_buffer *w,lie_glm53_gpu_buffer *fault,const lie_glm53_gpu_buffer *x,const lie_glm53_gpu_buffer *bias,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_combine_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *out,const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *w,const lie_glm53_gpu_buffer *b,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_dsa_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,lie_glm53_gpu_buffer *history,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_dsa_sparse_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,lie_glm53_gpu_buffer *history,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_dsa_verify_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,lie_glm53_gpu_buffer *history,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,uint32_t p,uint32_t t,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_dsa_mha_batch,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const b[GB_BUFFERS],lie_glm53_gpu_buffer *latent,lie_glm53_gpu_buffer *pool,lie_glm53_gpu_buffer *tail,lie_glm53_gpu_buffer *history,const lie_glm53_gpu_buffer *norm,const lie_glm53_gpu_buffer *bias,const lie_glm53_gpu_buffer *ape,const lie_glm53_gpu_buffer *wk,const lie_glm53_gpu_buffer *wv,uint32_t p,uint32_t t,uint32_t cap,lie_error *e)
STUB(lie_glm53_gpu_kda_prefill,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *b,lie_glm53_gpu_buffer *conv_history,lie_glm53_gpu_buffer *state_history,uint32_t h,uint32_t t,lie_error *e)
STUB(lie_glm53_gpu_kda_chunk,lie_glm53_gpu *g,lie_glm53_gpu_buffer *const *b,lie_glm53_gpu_buffer *w,uint32_t h,uint32_t t,lie_error *e)
#endif
#undef STUB
static lie_glm53_session *shared;
static void *wrong_thread(void *unused) {
    lie_error e={{0}};lie_glm53_session *copy=shared;float output=0;
    CHECK(lie_glm53_session_close(&copy,&e)==LIE_WRONG_OWNER && copy==shared);
    CHECK(lie_glm53_session_step(shared,0,&output,154880,&e)==LIE_WRONG_OWNER);
    int32_t token=0;CHECK(lie_glm53_session_prefill(shared,&token,1,&output,154880,&e)==LIE_WRONG_OWNER);
    lie_glm53_session_cancel(shared);return NULL;
}
int main(int argc,char **argv) {
    CHECK(argc==2);lie_error e={{0}};lie_gguf_catalog *c=NULL;lie_glm53_model *m=NULL;lie_glm53_session *s=(void *)1;
    CHECK(lie_gguf_catalog_open(argv[1],&c,&e)==LIE_OK);CHECK(lie_glm53_model_admit(&c,&m,&e)==LIE_OK);
    CHECK(lie_glm53_session_open(NULL,256,&s,&e)!=LIE_OK && !s);
    CHECK(lie_glm53_session_open(m,0,&s,&e)!=LIE_OK && !s);
    CHECK(lie_glm53_session_open(m,1048577,&s,&e)!=LIE_OK && !s);
    for(mode=1;mode<=2;++mode){CHECK(lie_glm53_session_open(m,256,&s,&e)!=LIE_OK && !s);CHECK(!live_handles);}
    mode=0;const unsigned failures[]={1,100,1200};
    for(unsigned i=0;i<3;++i){allocations=0;fail_after=failures[i];CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_RESOURCE_LIMIT && !s);CHECK(!live_handles);}
    fail_after=0;allocations=0;CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_OK);CHECK(live_handles && !numeric_calls);
    unsigned last_allocation=allocations;
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    for(unsigned last=last_allocation-1;last<=last_allocation;++last) {
        allocations=0;fail_after=last;
        CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_RESOURCE_LIMIT && !s && !live_handles && !numeric_calls);
    }
    fail_after=0;CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_OK);
    float output=-123;CHECK(lie_glm53_session_step(s,0,&output,1,&e)==LIE_BUFFER_SMALL && output==-123 && !numeric_calls);
    CHECK(lie_glm53_session_step_phase(s,(lie_glm53_phase)2,0,&output,154880,&e)==LIE_INVALID && output==-123 && !numeric_calls);
    CHECK(lie_glm53_session_step(s,-1,&output,154880,&e)==LIE_INVALID && !numeric_calls);
    int32_t prompt[]={0,154880};
    CHECK(lie_glm53_session_prefill(s,prompt,2,&output,154880,&e)==LIE_INVALID && !numeric_calls && !lie_glm53_session_position(s));
    CHECK(lie_glm53_session_prefill(s,prompt,1,&output,1,&e)==LIE_BUFFER_SMALL && !numeric_calls);
    CHECK(lie_glm53_session_prefill(s,prompt,0,&output,154880,&e)==LIE_INVALID && !numeric_calls);
    CHECK(lie_glm53_session_prefill(s,prompt,257,&output,154880,&e)==LIE_RESOURCE_LIMIT && !numeric_calls);
    shared=s;pthread_t t;CHECK(!pthread_create(&t,NULL,wrong_thread,NULL));CHECK(!pthread_join(t,NULL));
    CHECK(lie_glm53_session_step(s,0,&output,154880,&e)==LIE_CANCELLED && !numeric_calls && !lie_glm53_session_position(s));
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);CHECK(lie_glm53_session_close(&s,&e)==LIE_OK);
    CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_OK);
    CHECK(lie_glm53_session_step(s,0,&output,154880,&e)==LIE_UNSUPPORTED && numeric_calls==1 && !lie_glm53_session_position(s));
#if LIE_GLM53_GPU_SCOPES_PREFILL
    CHECK(scope_begins==1 && scope_ends==1 && !scope_active);
#else
    CHECK(!scope_begins && !scope_ends && !scope_active);
#endif
    CHECK(lie_glm53_session_step(s,0,&output,154880,&e)==LIE_BACKEND_FAILED && numeric_calls==1);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    allocations=0;fail_after=0;
    CHECK(lie_glm53_session_open_mtp(m,256,&s,&e)==LIE_OK && s && live_handles);
    unsigned mtp_allocations=allocations;
    CHECK(mtp_allocations>last_allocation && numeric_calls==1);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    for(unsigned fail=mtp_allocations-1;fail<=mtp_allocations;++fail) {
        allocations=0;fail_after=fail;
        CHECK(lie_glm53_session_open_mtp(m,256,&s,&e)==LIE_RESOURCE_LIMIT && !s);
        CHECK(!live_handles && numeric_calls==1);
    }
    fail_after=0;allocations=0;
    CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_OK && s);
    lie_glm53_session *retained=s;unsigned retained_handles=live_handles;
    close_failures=1;
    CHECK(lie_glm53_session_close(&s,&e)==LIE_BACKEND_FAILED && s==retained);
    CHECK(live_handles==retained_handles);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    allocations=0;fail_after=100;close_failures=1;
    CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_BACKEND_FAILED && s && live_handles);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    fail_after=0;
#ifndef GLM_BATCH_RECORD
    allocations=0;fail_after=0;mode=0;
    CHECK(lie_glm53_session_open(m,256,&s,&e)==LIE_OK && s);
    retained=s;mapping_close_fault=1;
    CHECK(lie_glm53_session_close(&s,&e)==LIE_BACKEND_FAILED && s==retained && !live_handles);
    CHECK(lie_glm53_session_close(&s,&e)==LIE_OK && !s && !live_handles);
    mapping_fd_fault=1;
    CHECK(lie_glm53_model_close_checked(&m,&e)==LIE_BACKEND_FAILED && m);
#endif
    CHECK(lie_glm53_weight(m,0,LIE_GLM53_KDA_Q));
    CHECK(lie_glm53_model_close_checked(&m,&e)==LIE_OK && !m);
    printf("CPU GLM session lifetime fixture: %u checks pass; no numerical forward or GPU access\n",checks);return 0;
}
