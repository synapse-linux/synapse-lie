/* SPDX-License-Identifier: MIT */
/* Host contract for per-slot tails and accepted PLE prefixes. */
#include "lie/cuda_qwen4exp_ple.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_ple_internal.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static _Alignas(256) unsigned char work[2u<<20];
static _Alignas(256) unsigned char state[1u<<20];
static size_t work_at,state_at;
static unsigned embeds,projections,gates,convs,prefixes;
static uint32_t seen_rows[2],seen_keep[2];
static void *seen_tail[2],*seen_candidate[2],*seen_status[2];
static lie_cuda_span take(unsigned char *base,size_t *at,uint64_t bytes) {
    *at=(*at+255u)&~(size_t)255u;
    lie_cuda_span s={base+*at,bytes};*at+=(size_t)bytes;return s;
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f,void *stream,
    lie_cuda_span upstream,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    (void)w;(void)m;(void)stride;(void)x;(void)y;(void)f;(void)stream;
    (void)upstream;(void)partials;(void)mode;(void)e;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_validate(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f,void *stream,
    lie_cuda_span upstream,lie_error *e) {
    (void)w;(void)m;(void)stride;(void)x;(void)y;(void)f;(void)stream;
    (void)upstream;(void)e;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t m,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t f,void *stream,
    lie_cuda_span upstream,lie_cuda_span partials,uint32_t mode,lie_error *e) {
    (void)w;(void)m;(void)stride;(void)x;(void)y;(void)f;(void)stream;
    (void)upstream;(void)partials;(void)mode;(void)e;++projections;return LIE_OK;
}
lie_status lie_cuda_ple_embed(const lie_cuda_ple_args *a,lie_error *e) {
    (void)e;assert(a->rows==3);++embeds;return LIE_OK;
}
lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *a,lie_error *e) {
    (void)e;assert(a->rows==3);++gates;return LIE_OK;
}
lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *a,lie_error *e) {
    (void)e;assert(convs<2);seen_rows[convs]=a->rows;
    seen_tail[convs]=a->buffers[LIE_PLE_TAIL].data;
    seen_status[convs]=a->buffers[LIE_PLE_STATUS].data;++convs;return LIE_OK;
}
lie_status lie_cuda_ple_prefix(const lie_cuda_ple_args *a,uint32_t keep,
    lie_cuda_span candidate,lie_error *e) {
    (void)a;(void)e;assert(prefixes<2);seen_keep[prefixes]=keep;
    seen_candidate[prefixes]=candidate.data;++prefixes;return LIE_OK;
}

static lie_cuda_qwen4exp_ple_cohort_args make_args(
    lie_cuda_qwen4exp_ple_cohort_segment segments[2]) {
    lie_cuda_qwen4exp_ple_cohort_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI,
        .struct_bytes=sizeof(a),.segment_count=2,.segments=segments};
    lie_cuda_qwen4exp_ple_args *p=&a.layer;
    p->abi_version=LIE_CUDA_QWEN4EXP_PLE_ABI;p->struct_bytes=sizeof(*p);
    p->keep=1;p->ple=(lie_cuda_ple_args){.abi_version=LIE_CUDA_PLE_ABI,
        .struct_bytes=sizeof(p->ple),.rows=3,.dims=2560,.streams=4,
        .heads=16,.head_dim=160,.taps=4,.dilation=3,.table_bits=16,
        .epsilon=1.e-6f,.embedding_scale=1.f,.stream=(void *)(uintptr_t)1};
    lie_cuda_ple_sizes z={0};assert(lie_cuda_ple_layout(&p->ple,&z,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i)
        if(z.bytes[i])p->ple.buffers[i]=take(work,&work_at,z.bytes[i]);
    p->ple.buffers[LIE_PLE_OUT]=p->ple.buffers[LIE_PLE_H];
    p->ple.buffers[LIE_PLE_SCALES]=(lie_cuda_span){0};
    p->ple.buffers[LIE_PLE_BIASES]=(lie_cuda_span){0};
    p->ple.buffers[LIE_PLE_UPSTREAM_STATUS]=take(work,&work_at,4);
    /* The workspace arena is disjoint; use explicit status words for the
     * first slot and its peer. */
    p->ple.buffers[LIE_PLE_STATUS]=take(work,&work_at,4);
    p->key_weight=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x40000000,UINT64_C(2560)*10240/32*34},
        .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={2560,10240}};
    p->value_weight=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x50000000,UINT64_C(2560)*2560/32*34},
        .type=LIE_GGUF_Q8_0,.rank=2,.dimensions={2560,2560}};
    segments[0]=(lie_cuda_qwen4exp_ple_cohort_segment){
        .row_offset=0,.rows=2,.keep=1,
        .tail=take(state,&state_at,z.bytes[LIE_PLE_TAIL]),
        .candidate=take(state,&state_at,z.bytes[LIE_PLE_TAIL]),
        .status=p->ple.buffers[LIE_PLE_STATUS]};
    segments[1]=(lie_cuda_qwen4exp_ple_cohort_segment){
        .row_offset=2,.rows=1,.keep=0,
        .tail=take(state,&state_at,z.bytes[LIE_PLE_TAIL]),
        .candidate=take(state,&state_at,z.bytes[LIE_PLE_TAIL]),
        .status=take(state,&state_at,4)};
    return a;
}

int main(void) {
    lie_cuda_qwen4exp_ple_cohort_segment segments[2];
    lie_cuda_qwen4exp_ple_cohort_args a=make_args(segments);
    lie_cuda_qwen4exp_ple_sizes sizes={0};lie_error e={0};
    lie_status result=lie_cuda_qwen4exp_ple_cohort_validate(&a,&sizes,&e);
    if(result!=LIE_OK)fprintf(stderr,"PLE cohort validation: %s (%d)\n",e.message,result);
    assert(result==LIE_OK);
    assert(sizes.ple.tail_rows==9&&sizes.tail_candidate_bytes==segments[0].tail.bytes);
    assert(lie_cuda_qwen4exp_ple_cohort_enqueue(&a,&e)==LIE_OK);
    assert(embeds==1&&projections==2&&gates==1&&convs==2&&prefixes==2);
    assert(seen_rows[0]==2&&seen_rows[1]==1);
    assert(seen_tail[0]==segments[0].tail.data&&seen_tail[1]==segments[1].tail.data);
    assert(seen_status[0]==segments[0].status.data&&seen_status[1]==segments[1].status.data);
    assert(seen_keep[0]==1&&seen_keep[1]==0);
    assert(seen_candidate[0]==segments[0].candidate.data&&seen_candidate[1]==segments[1].candidate.data);
    segments[1].row_offset=1;
    assert(lie_cuda_qwen4exp_ple_cohort_validate(&a,&sizes,&e)==LIE_INVALID);
    segments[1].row_offset=2;segments[1].keep=2;
    assert(lie_cuda_qwen4exp_ple_cohort_validate(&a,&sizes,&e)==LIE_INVALID);
    segments[1].keep=0;segments[1].tail=segments[0].tail;
    assert(lie_cuda_qwen4exp_ple_cohort_validate(&a,&sizes,&e)==LIE_INVALID);
    return 0;
}
