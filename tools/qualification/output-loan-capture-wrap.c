/* SPDX-License-Identifier: MIT */
#include "output-loan-capture.h"
#include <unistd.h>
bool __real_lie_hip_qwen_dense_f16(const void *,const void *,float *,
    size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_dense_f16(const void *weights,const void *input,
    float *output,size_t rows,size_t m,size_t k,void *stream) {
    const bool ok=__real_lie_hip_qwen_dense_f16(weights,input,output,rows,m,k,stream);
    if (!ok || rows!=2048 || m!=2560 || k!=6144) return ok;
    static uint32_t sequence;
    if (sequence>=LIE_OUTPUT_LOAN_EVENTS) return false;
    char data[LIE_OUTPUT_LOAN_BYTES];
    const size_t size=lie_output_loan_format(data,sizeof(data),++sequence,
        weights,input,output,rows,m,k,stream);
    /* One bounded write to the already-owned stderr. A short/failed metadata
     * write fails the diagnostic after enqueue; never launch or retry again. */
    return size && write(STDERR_FILENO,data,size)==(ssize_t)size;
}
