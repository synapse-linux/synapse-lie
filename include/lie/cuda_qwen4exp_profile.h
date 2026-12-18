/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_PROFILE_H
#define LIE_CUDA_QWEN4EXP_PROFILE_H
#include <stdint.h>
#include <string.h>

/* Creator-thread diagnostics only. No CUDA event, allocation, logging or
 * synchronization in numerical dispatch. Captured calls describe graph
 * construction, NOT device execution; replay is counted by the runtime. */
#define LIE_QWEN4EXP_PROFILE_BINS 256u
enum lie_qwen4exp_dense_path {
    LIE_Q4_PATH_Q8_K32, LIE_Q4_PATH_Q8_K64, LIE_Q4_PATH_Q8_PREFILL,
    LIE_Q4_PATH_BF16, LIE_Q4_PATH_F16, LIE_Q4_PATH_F32, LIE_Q4_PATH_FP8,
    LIE_Q4_PATH_Q8_SCALAR,LIE_Q4_PATH_Q8_PACKED_K32,
    LIE_Q4_PATH_Q8_DS4,LIE_Q4_PATH_Q8_DS4_SPLIT8,
    LIE_Q4_PATH_F16_DS4,LIE_Q4_PATH_F32_DS4,
    LIE_Q4_PATH_F16_DS4_TC,LIE_Q4_PATH_F32_DS4_TC,
    LIE_Q4_PATH_Q8_DS4_PACKED,LIE_Q4_PATH_Q8_DS4_PACKED_SPLIT8,
    LIE_Q4_PATH_F16_DS4_BLAS,LIE_Q4_PATH_Q8_DS4_BLAS,LIE_Q4_PATH_F32_DS4_BLAS,
    LIE_Q4_PATH_Q4_DS4,LIE_Q4_PATH_Q4_DS4_BLAS,LIE_Q4_PATH_Q8_GDN_PREFILL,
    LIE_Q4_PATH_HC_COMPLETE_PREFILL,LIE_Q4_PATH_HC_F16_SUBSET_PREFILL,
    LIE_Q4_PATH_Q8_QSA_PREFILL,LIE_Q4_PATH_NATIVE_F32_EXACT_BF16_DECODE,
    LIE_Q4_PATH_F16_HC_INPUT_REUSE_PREFILL,
    LIE_Q4_PATH_SHARED_Q8_PREFILL_RESIDENT,LIE_Q4_PATH_SHARED_Q8_PREFILL_TRANSIENT,
    LIE_Q4_PATH_SHARED_Q8_DOWN_PREFILL,
    LIE_Q4_PATH_F16_HC_COHORT_DECODE,
    LIE_Q4_PATH_F32_SHARED_GATE_COHORT_DECODE
};
enum lie_qwen4exp_fp8_reason {
    LIE_Q4_FP8_SELECTED, LIE_Q4_FP8_NON_Q8, LIE_Q4_FP8_DECODE,
    LIE_Q4_FP8_DISABLED, LIE_Q4_FP8_GUARDED, LIE_Q4_FP8_GEOMETRY,
    LIE_Q4_FP8_SCRATCH, LIE_Q4_FP8_BUDGET, LIE_Q4_FP8_UNSUPPORTED
};
typedef struct {
    uint64_t direct,captured;
} lie_qwen4exp_profile_count;
typedef struct {
    /* mode,type,M,N,K,path,FP8 reason,rows per CTA,planned split,output F32 */
    uint32_t key[10];
    uint64_t direct,captured;
} lie_qwen4exp_dispatch_bin;
typedef struct {
    uint32_t count,capturing;
    uint64_t overflow_calls;
    uint64_t fp8_stages,fp8_hits,fp8_budget_denials,fp8_stage_failures;
    lie_qwen4exp_profile_count moe[2][2][2]; /* mode,grouped,shared-fused */
    lie_qwen4exp_profile_count packed_gate_up_prefill;
    lie_qwen4exp_profile_count packed_down_prefill;
    lie_qwen4exp_profile_count packed_gate_up_decode;
    lie_qwen4exp_profile_count packed_down_decode;
    lie_qwen4exp_dispatch_bin bins[LIE_QWEN4EXP_PROFILE_BINS];
} lie_qwen4exp_dispatch_profile;
typedef struct {
    uint64_t capture_attempts[2],captures[2],replays[2]; /* prefix,suffix */
    uint64_t disabled,ple_pointer_invalidations,window_invalidations;
} lie_qwen4exp_graph_profile;

static inline void lie_qwen4exp_profile_increment(uint64_t *n) {
    if(*n!=UINT64_MAX)++*n;
}
static inline void lie_qwen4exp_profile_record(
    lie_qwen4exp_dispatch_profile *p,const uint32_t key[10]) {
    if(!p)return;
    uint32_t i=0;
    for(;i<p->count&&i<LIE_QWEN4EXP_PROFILE_BINS;++i)
        if(!memcmp(p->bins[i].key,key,sizeof(p->bins[i].key)))break;
    if(i==LIE_QWEN4EXP_PROFILE_BINS) {
        lie_qwen4exp_profile_increment(&p->overflow_calls);return;
    }
    if(i==p->count) {
        memcpy(p->bins[i].key,key,sizeof(p->bins[i].key));++p->count;
    }
    lie_qwen4exp_profile_increment(p->capturing?&p->bins[i].captured:
        &p->bins[i].direct);
}
#endif
