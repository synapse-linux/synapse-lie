/* SPDX-License-Identifier: MIT */
/* Native GGUF projections around the unchanged Spark retained GDN controller. */
#include "lie/cuda_qwen4exp_gdn_cycle.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return a.bytes&&b.bytes&&(x<y?y-x<a.bytes:x-y<b.bytes);
}
static lie_status prepare(lie_cuda_gdn_cycle *owner,lie_pending_rows_ticket ticket,
    uint32_t layer,const lie_cuda_qwen4exp_gdn_cycle_args *a,
    lie_cuda_gdn_round_args *round,lie_cuda_qwen4exp_gdn_projection_args *projection,uint32_t enqueue,lie_error *e) {
    if(!a||(uintptr_t)a%_Alignof(lie_cuda_qwen4exp_gdn_cycle_args)||
       a->abi_version!=LIE_CUDA_QWEN4EXP_GDN_CYCLE_ABI||a->struct_bytes!=sizeof(*a)||
       a->projection.mode!=LIE_CUDA_QMM_DECODE||
       a->projection.packed_projection.data||a->projection.packed_projection.bytes||
       a->reserved||a->extra_outer_count>240u||
       ((a->extra_outer_count==0u)!=(a->extra_outer==NULL))||
       ((a->guard.data==NULL)!=(a->guard.bytes==0u))||
       (a->guard.data&&a->guard.bytes!=4u))
        return bad(e,"Invalid native GDN cycle ABI, phase or borrowed projection binding");
    const uint64_t extra_bytes=(uint64_t)a->extra_outer_count*sizeof(lie_cuda_span);
    if(extra_bytes && ((uintptr_t)a->extra_outer%_Alignof(lie_cuda_span) ||
       extra_bytes>UINTPTR_MAX-(uintptr_t)a->extra_outer ||
       overlap((lie_cuda_span){(void *)a,sizeof(*a)},
               (lie_cuda_span){(void *)a->extra_outer,extra_bytes})))
        return bad(e,"Invalid native GDN enclosing-operand list");
    lie_status s=enqueue?lie_cuda_gdn_cycle_layer(owner,ticket,layer,&a->weights,round,e):
        lie_cuda_gdn_cycle_layer_inspect(owner,ticket,layer,&a->weights,round,e);
    if(s!=LIE_OK)return s;
    if(round->front.nk!=16u||round->front.nv!=48u||a->projection.rows!=round->front.rows||
       a->projection.stream!=round->front.stream||a->output.rank!=2u||
       a->output.dimensions[0]!=6144u||a->output.dimensions[1]!=2560u)
        return bad(e,"Native GDN projections differ from their canonical cycle geometry");
    *projection=a->projection;projection->packed_projection=round->front.buffers[LIE_GDN_IO_P];
    s=lie_cuda_qwen4exp_gdn_projection_validate(projection,e);if(s!=LIE_OK)return s;
    uint32_t factory=!round->tree.buffers[LIE_GDN_TREE_Y].data&&!round->tree.buffers[LIE_GDN_TREE_Y].bytes;
    if(a->guard.data)
        s=factory?lie_cuda_gdn_round_factory_guard_validate(round,a->guard,e):
            lie_cuda_gdn_round_guard_validate(round,a->guard,e);
    else
        s=factory?lie_cuda_gdn_round_factory_validate(round,e):
            lie_cuda_gdn_round_validate(round,e);
    if(s!=LIE_OK)return s;
    lie_cuda_span values=round->back.buffers[LIE_GDN_IO_OUT];
    s=a->guard.data?lie_cuda_qwen4exp_dense_mm_guarded_validate_with_partials_mode(&a->output,
        projection->rows,6144u,values,a->branch_output,0,projection->stream,a->guard,
        projection->q8_partials,LIE_CUDA_QMM_DECODE,e):
        lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&a->output,projection->rows,
            6144u,values,a->branch_output,0,projection->stream,projection->q8_partials,LIE_CUDA_QMM_DECODE,e);
    if(s!=LIE_OK)return s;
    const lie_cuda_span outer[]={projection->qkv.encoded,projection->gate.encoded,
        projection->beta.encoded,projection->alpha.encoded,a->output.encoded,
        projection->x,projection->projected,projection->q8_partials,a->branch_output,
        a->guard,{(void *)a,sizeof(*a)}};
    enum { BASE_COUNT=sizeof(outer)/sizeof(outer[0]) };
    lie_cuda_span all[256];
    for(unsigned i=0;i<BASE_COUNT;++i)all[i]=outer[i];
    uint32_t count=BASE_COUNT;
    if(extra_bytes)all[count++]=(lie_cuda_span){(void *)a->extra_outer,extra_bytes};
    for(uint32_t i=0;i<a->extra_outer_count;++i)all[count++]=a->extra_outer[i];
    for(uint32_t i=0;i<count;++i)
        for(uint32_t j=0;j<i;++j)if(overlap(all[i],all[j])) {
            if(e)snprintf(e->message,sizeof(e->message),
                "Native GDN cycle enclosing operands overlap: slots %u/%u, bytes %llu/%llu",
                j,i,(unsigned long long)all[j].bytes,(unsigned long long)all[i].bytes);
            return LIE_INVALID;
        }
    return lie_cuda_gdn_cycle_outer_validate(owner,ticket,all,count,e);
}
lie_status lie_cuda_qwen4exp_gdn_cycle_validate(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t layer,const lie_cuda_qwen4exp_gdn_cycle_args *a,lie_error *e) {
    lie_cuda_gdn_round_args round;lie_cuda_qwen4exp_gdn_projection_args projection;
    return prepare(owner,ticket,layer,a,&round,&projection,0u,e);
}
static lie_status aborted(lie_cuda_gdn_cycle *owner,lie_pending_rows_ticket ticket,
    lie_status original,lie_error *e) {
    lie_error saved={0},cleanup={0};if(e)saved=*e;
    lie_status s=lie_cuda_gdn_cycle_abort(owner,ticket,&cleanup);
    if(e)*e=s==LIE_OK?saved:cleanup;
    return s==LIE_OK?original:s;
}
lie_status lie_cuda_qwen4exp_gdn_cycle_enqueue(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t layer,const lie_cuda_qwen4exp_gdn_cycle_args *a,lie_error *e) {
    lie_cuda_gdn_round_args round;lie_cuda_qwen4exp_gdn_projection_args projection;
    lie_status s=prepare(owner,ticket,layer,a,&round,&projection,1u,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_gdn_projection_enqueue(&projection,e);
    if(s==LIE_OK)s=lie_cuda_gdn_cycle_enqueue(owner,ticket,layer,&round,a->guard,e);
    if(s==LIE_OK) {
        lie_cuda_span values=round.back.buffers[LIE_GDN_IO_OUT];
        s=a->guard.data?lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&a->output,
            projection.rows,6144u,values,a->branch_output,0,projection.stream,a->guard,
            projection.q8_partials,LIE_CUDA_QMM_DECODE,e):
            lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->output,projection.rows,
                6144u,values,a->branch_output,0,projection.stream,projection.q8_partials,LIE_CUDA_QMM_DECODE,e);
    }
    return s==LIE_OK?LIE_OK:aborted(owner,ticket,s,e);
}
