/* SPDX-License-Identifier: MIT */
/* Private Linux LP64 HIPBLAS call observation,never a numerical replacement. */
#ifndef LIE_QUAL_HC_BLAS_NOTE_H
#define LIE_QUAL_HC_BLAS_NOTE_H
#include <stdbool.h>
#include <stdint.h>
typedef struct {
    int32_t source,status,trans_a,trans_b,m,n,k,a_type,b_type,c_type,
        lda,ldb,ldc,compute_type,algorithm;
} lie_qual_hc_blas_note;
/* One explicitly armed first-HC graph-node window. No operand/address export;
 * wrappers forward every original argument exactly once,including other calls. */
bool lie_qual_hc_blas_begin(void);
bool lie_qual_hc_blas_finish(lie_qual_hc_blas_note *);
void lie_qual_hc_blas_cancel(void);
#endif
