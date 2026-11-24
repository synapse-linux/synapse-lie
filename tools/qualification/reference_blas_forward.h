/* SPDX-License-Identifier: MIT */
/* Private reference diagnostic. No graph callback, device read or forward math. */
#ifndef LIE_QUAL_REFERENCE_BLAS_FORWARD_H
#define LIE_QUAL_REFERENCE_BLAS_FORWARD_H
#include "hc_blas_note.h"
#include <stdbool.h>
#include <stdint.h>
typedef struct {
    uint32_t calls;
    bool busy, failed, first_seen, complete;
    int32_t first_forward_exit;
    lie_qual_hc_blas_note note;
} lie_qual_reference_blas_forward;
typedef int32_t (*lie_qual_reference_forward_fn)(void *);
/* First call must be the complete first2048-token batch. Every accepted call
 * forwards once; observation failure is sticky and fails the diagnostic.
 * The original API exit is retained separately when observation fails. */
int32_t lie_qual_reference_blas_forward_once(lie_qual_reference_blas_forward *,
    bool first_batch, lie_qual_reference_forward_fn, void *);
#endif
