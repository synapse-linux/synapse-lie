/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q2_CODE_WINDOW_H
#define LIE_CUDA_SPARK_Q2_CODE_WINDOW_H
#include <stdint.h>
#if defined(__CUDACC__)
#define LIE_Q2_CODE_HD __host__ __device__
#else
#define LIE_Q2_CODE_HD
#endif
/* Each lane's four fields occur at base+{0,2,16,18}, base in{0,4,8,12}.
 * Keep the only variable shift outside the value loop. No reconstructed
 * floating-point value, packed source layout or register fragment changes. */
static LIE_Q2_CODE_HD inline uint32_t lie_q2_code_window(uint32_t codes,
    uint32_t lane) {
    return codes>>((lane&3u)*4u);
}
/* Private callers supply value in0..3. Maximum shift is18, never32. */
static LIE_Q2_CODE_HD inline uint32_t lie_q2_code_field(uint32_t window,
    uint32_t value) {
    return (window>>((value&1u)*2u+(value>>1u)*16u))&3u;
}
static inline int lie_spark_q2_code_window_enabled(void) {
#if defined(LIE_SPARK_Q2_PREFILL_CODE_WINDOW_DIAGNOSTIC) && LIE_SPARK_Q2_PREFILL_CODE_WINDOW_DIAGNOSTIC
    return 1;
#else
    return 0;
#endif
}
#undef LIE_Q2_CODE_HD
#endif
