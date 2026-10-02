/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GUARD_INTERNAL_H
#define LIE_CUDA_GUARD_INTERNAL_H
#include "lie/cuda_qmm.h"
#include <stdio.h>
/* Called only after all operand extents have passed their normal validator.
 * Guard is immutable U32 and must not overlap any required canonical extent. */
static inline lie_status lie_cuda_guard_spans(lie_cuda_span guard,const lie_cuda_span *spans,const uint64_t *bytes,unsigned count,lie_error *e) {
    uintptr_t p=(uintptr_t)guard.data;
    if(!p || p%4 || guard.bytes<4 || p>UINTPTR_MAX-4) {
        if(e)snprintf(e->message,sizeof(e->message),"Invalid immutable CUDA upstream status");
        return LIE_INVALID;
    }
    for(unsigned i=0;i<count;++i) { uintptr_t q=(uintptr_t)spans[i].data;
        if(bytes[i] && p<q+bytes[i] && q<p+4) {
            if(e)snprintf(e->message,sizeof(e->message),"CUDA upstream status overlaps an operand");
            return LIE_INVALID;
        }
    }
    return LIE_OK;
}
#endif
