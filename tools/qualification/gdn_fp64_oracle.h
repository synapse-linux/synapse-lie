/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_GDN_FP64_ORACLE_H
#define LIE_QUAL_GDN_FP64_ORACLE_H
#include <stdbool.h>
#include <stdint.h>
/* Caller owns all spans. state is widened initial F32 and receives final F64.
 * raw is tokens*vh*d, stats tokens*kh*4, epilogue vh*d. No CPU forward. */
bool lie_qual_gdn_fp64(const float *conv,const float *scales,const float *ab,
 const float *native_last,const float *norm,const float *z,double eps,
 unsigned tokens,unsigned kh,unsigned vh,unsigned d,double *state,double *raw,
 double *stats,double *epilogue);
bool lie_qual_gdn_fp64_fixture(void);
#endif
