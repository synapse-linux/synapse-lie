/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_PREFILL_VARIANTS_H
#define LIE_CUDA_QSA_PREFILL_VARIANTS_H
#include "lie/cuda_qwen4exp_attention.h"
#include "lie/cuda_qmm.h"

/* begin() owns the idle runtime and binds one slot for the whole window.
 * The experimental build allows the same serial geometry when other states
 * are resident. Never use slot capacity as the number of rows to submit. */
static inline int lie_cuda_qsa_prefill_slots(uint32_t slots) {
#if LIE_SPARK_QSA_MULTISLOT_PREFILL
    return slots>=1u&&slots<=8u;
#else
    return slots==1u;
#endif
}

static inline int lie_cuda_qsa_refine_geometry(uint32_t slots,uint32_t bits,
    uint32_t tile,uint32_t capacity) {
    return lie_cuda_qsa_prefill_slots(slots)&&bits==8u&&tile==256u&&
        capacity>=131328u&&capacity<=262144u;
}

static inline uint32_t lie_cuda_qsa_window_variants(uint32_t mode,
    uint32_t native,uint32_t refine) {
    if(mode!=LIE_CUDA_QMM_PREFILL)return 0u;
    return native|(refine?LIE_CUDA_QWEN4EXP_QSA_REFINE:0u);
}

/* The owner checks model format before selecting the GB10 leaves. */
static inline uint32_t lie_cuda_qsa_native_prefill_variants(
    unsigned major,unsigned minor,unsigned sms,uint32_t sessions,
    uint32_t bits,uint32_t tile,uint32_t capacity) {
    if(major!=12u||minor!=1u||sms!=48u||!lie_cuda_qsa_prefill_slots(sessions)||bits!=8u||tile!=256u||
       capacity<32768u||capacity>262144u)return 0u;
    uint32_t variants=0u;
#if LIE_SPARK_QSA_NATIVE_SCORE
    variants|=LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE;
#endif
#if LIE_SPARK_QSA_NATIVE_SELECT
    if(capacity>=65792u)variants|=LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT;
#endif
    return variants;
}

static inline uint32_t lie_cuda_qsa_fullwarp_width(
    uint32_t rows,uint32_t context,uint32_t budget) {
    if(rows!=256u||budget!=2048u||context<32768u||context>131072u||
       context%256u)return 0u;
    return context<98304u?16u:32u;
}

static inline int lie_cuda_qsa_register_select(
    uint32_t rows,uint32_t context,uint32_t ratio,uint32_t budget) {
    return rows==256u&&context>=65792u&&context<=131072u&&
        context%256u==0u&&ratio==4u&&budget==2048u;
}

#ifdef __cplusplus
extern "C" {
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE
lie_status lie_cuda_qsa_fullwarp_rows_enqueue(const lie_cuda_qsa_score_args *,
    uint32_t cache_capacity,lie_cuda_span sticky,lie_error *);
#endif
#if LIE_SPARK_QSA_NATIVE_SELECT
lie_status lie_cuda_qsa_register_select_enqueue(const lie_cuda_qsa_select_args *,
    lie_cuda_span global,lie_cuda_span rows,lie_error *);
#endif
#ifdef __cplusplus
}
#endif
#endif
