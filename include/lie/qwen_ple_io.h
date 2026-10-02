/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PLE_IO_H
#define LIE_QWEN_PLE_IO_H
#include "lie/io.h"
#include "lie/qwen_ple_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Submit an owned descriptor copy using lie_io_submit(q,lie_qwen_ple_read_run,
 * &request,sizeof(request),&ticket). The descriptor's pointers remain loans:
 * weights/index and IDs are immutable, output/scratch exclusive until release.
 * No eager table load, GPU call, allocation or token-history commit occurs.
 * Output may be caller-provided pinned host memory; only release the I/O result
 * after a consuming asynchronous GPU transfer has completed, even on cancel.
 * Completion.arguments contains this copied descriptor with gather stats.
 * Stats/data are valid only for status==LIE_OK and cancelled==0. */
typedef struct {
    const lie_qwen_ple_weights *weights;
    const uint64_t *ids;
    uint32_t count;
    void *output,*scratch;
    size_t output_bytes,scratch_bytes;
    lie_affine4_gather_stats stats;
} lie_qwen_ple_read;
lie_status lie_qwen_ple_read_run(const lie_io_task *,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
