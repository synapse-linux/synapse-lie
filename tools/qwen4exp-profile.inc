/* SPDX-License-Identifier: MIT */
/* Shared client formatting of C17-owned counters. Called outside trial clocks.
 * Enqueues during capture are construction counts, not device replay counts. */
#ifndef LIE_QWEN4EXP_PROFILE_FORMAT_INC
#define LIE_QWEN4EXP_PROFILE_FORMAT_INC
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_qwen4exp_weights.h"
#include <inttypes.h>
#include <stdio.h>
static lie_status qwen4exp_profile_write(FILE *out,
    const lie_qwen4exp_dispatch_profile *p,
    const lie_cuda_qwen4exp_weights_state *ws,
    const lie_qwen4exp_graph_profile *graphs) {
    const char *paths[]={"q8_mma_k32","q8_mma_k64","q8_prefill",
        "bf16_mm","f16_mm","f32_mm","fp8_prefill","q8_scalar","q8_packed_k32",
        "q8_ds4_raw","q8_ds4_raw_split8","f16_ds4_native","f32_ds4_native","f16_ds4_tf32_prefill","f32_ds4_tf32_prefill","q8_ds4_packed","q8_ds4_packed_split8",
        "f16_ds4_blas_prefill","q8_ds4_blas_prefill","f32_ds4_blas_prefill","q4_ds4_raw","q4_ds4_blas_prefill","q8_gdn_prepared_prefill"};
    const char *reasons[]={"selected","non_q8","decode","disabled","guarded",
        "source_or_geometry","scratch","budget","unsupported"};
    fprintf(out,",\"execution_profile\":{\"schema\":\"synapse-lie.qwen4exp-dispatch.v1\","
        "\"compiled_q8_decode_k\":%u,\"overflow_calls\":%"PRIu64","
        "\"fp8\":{\"budget_bytes\":%"PRIu64",\"resident_bytes\":%"PRIu64","
        "\"stages\":%"PRIu64",\"cache_hits\":%"PRIu64",\"budget_denials\":%"PRIu64","
        "\"stage_failures\":%"PRIu64"},\"packed_expert_bytes\":%"PRIu64","
        "\"packed_dense_decode_bytes\":%"PRIu64","
        "\"packed_joint_decode_bytes\":%"PRIu64","
        "\"packed_resident_mask\":%u,\"weight_resident_bytes\":%"PRIu64","
        "\"packed_gate_up_prefill\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_down_prefill\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_gate_up_decode\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},"
        "\"packed_down_decode\":{\"direct_enqueues\":%"PRIu64","
        "\"capture_enqueues\":%"PRIu64"},\"graphs\":{"
        "\"prefix\":{\"attempts\":%"PRIu64",\"captures\":%"PRIu64",\"replays\":%"PRIu64"},"
        "\"suffix\":{\"attempts\":%"PRIu64",\"captures\":%"PRIu64",\"replays\":%"PRIu64"},"
        "\"disabled\":%"PRIu64",\"ple_pointer_invalidations\":%"PRIu64","
        "\"window_invalidations\":%"PRIu64"},\"dense\":[",
        lie_cuda_qwen4exp_dense_q8_decode_profile(),p->overflow_calls,
        ws->fp8_prefill_budget_bytes,ws->fp8_prefill_bytes,p->fp8_stages,p->fp8_hits,
        p->fp8_budget_denials,p->fp8_stage_failures,ws->packed_expert_bytes,
        ws->packed_dense_decode_bytes,ws->packed_joint_decode_bytes,
        ws->packed_resident,ws->resident_bytes,
        p->packed_gate_up_prefill.direct,p->packed_gate_up_prefill.captured,
        p->packed_down_prefill.direct,p->packed_down_prefill.captured,
        p->packed_gate_up_decode.direct,p->packed_gate_up_decode.captured,
        p->packed_down_decode.direct,p->packed_down_decode.captured,
        graphs->capture_attempts[0],graphs->captures[0],graphs->replays[0],
        graphs->capture_attempts[1],graphs->captures[1],graphs->replays[1],
        graphs->disabled,graphs->ple_pointer_invalidations,graphs->window_invalidations);
    for(uint32_t i=0;i<p->count;++i) {
        const lie_qwen4exp_dispatch_bin *b=&p->bins[i];const uint32_t *k=b->key;
        fprintf(out,"%s{\"phase\":\"%s\",\"gguf_type\":%u,\"m\":%u,\"n\":%u,\"k\":%u,"
            "\"path\":\"%s\",\"fp8_reason\":\"%s\",\"rows_per_cta\":%u,\"split_k\":%u,"
            "\"output_f32\":%u,\"direct_enqueues\":%"PRIu64",\"capture_enqueues\":%"PRIu64"}",
            i?",":"",k[0]==LIE_CUDA_QMM_PREFILL?"prefill":"decode",k[1],k[2],k[3],k[4],
            paths[k[5]],reasons[k[6]],k[7],k[8],k[9],b->direct,b->captured);
    }
    fputs("],\"moe\":[",out);unsigned comma=0;
    for(unsigned mode=0;mode<2;++mode)for(unsigned grouped=0;grouped<2;++grouped)
        for(unsigned fused=0;fused<2;++fused) {
            const lie_qwen4exp_profile_count *n=&p->moe[mode][grouped][fused];
            if(!n->direct&&!n->captured)continue;
            fprintf(out,"%s{\"phase\":\"%s\",\"grouped\":%s,\"shared_fused\":%s,"
                "\"direct_enqueues\":%"PRIu64",\"capture_enqueues\":%"PRIu64"}",
                comma++?",":"",mode==LIE_CUDA_QMM_PREFILL?"prefill":"decode",
                grouped?"true":"false",fused?"true":"false",n->direct,n->captured);
        }
    fputs("]}",out);
    return ferror(out)?LIE_BACKEND_FAILED:LIE_OK;
}
#endif
