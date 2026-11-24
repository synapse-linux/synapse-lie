/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_HC_COMBINE_FP64_H
#define LIE_QUAL_HC_COMBINE_FP64_H
#include <stdbool.h>
#include <stdint.h>
/* Original neural arithmetic runs exclusively in the independent GPU entry.
 * Borrowed spans must survive a failed drain until process retirement. */
bool lie_qual_hc_fp64(const float *,const float *,const float *,const float *,
    const float *,uint32_t,uint32_t,uint32_t,uint32_t,double,double *,double *,double *);
bool lie_qual_hc_fp64_fixture(void);
#endif
