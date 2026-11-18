/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_PROJECTION_FP64_ORACLE_H
#define LIE_QUAL_PROJECTION_FP64_ORACLE_H
#include <stdbool.h>
#include <stdint.h>
/* Four rows, row-major W[M,K] and X[4,K]. Every dot product executes on GPU;
 * caller retains all spans through success, or process retirement on failure. */
bool lie_qual_projection_fp64(const double *,const double *,uint32_t,uint32_t,double *);
bool lie_qual_projection_fp64_fixture(void);
#endif
