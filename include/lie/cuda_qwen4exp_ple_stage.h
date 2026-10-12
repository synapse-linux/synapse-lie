/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_PLE_STAGE_H
#define LIE_CUDA_QWEN4EXP_PLE_STAGE_H
#include "lie/cuda_qwen4exp_compute.h"
#include "lie/cuda_qwen4exp_ple_rows.h"
#include "lie/cuda_qwen4exp_state.h"
#include "lie/qwen4exp_ple_table.h"
#ifdef __cplusplus
extern "C" {
#endif

/* One submitted PLE gather is paired with the exact active state generation
 * whose tokens produced its row IDs. The state ticket is an identity witness;
 * normal state ownership rules still require the caller to retain the active
 * window through compute, seal and resolve. */
typedef struct {
    const lie_qwen4exp_gguf *model;
    lie_cuda_qwen_state_ticket state;
    lie_qwen4exp_ple_table_ticket gather;
    uint32_t row_count;
} lie_cuda_qwen4exp_ple_stage_ticket;

#define LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SLOTS 16u
/* The joined gather borrows its physical row IDs and output until release and
 * H2D completion. State tickets and joined IDs remain identity/lifetime
 * witnesses for the subsequent cohort compute bind. */
typedef struct {
    const lie_qwen4exp_gguf *model;
    uint32_t count,rows,ple_row_count;
    lie_cuda_qwen_state_ticket states[LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SLOTS];
    int32_t *joined_ids;
    uint32_t *ple_row_ids;
    void *ple_words_host;
    size_t ple_words_bytes;
    lie_qwen4exp_ple_table_ticket gather;
} lie_cuda_qwen4exp_ple_cohort_stage_ticket;

/* Plan physical table IDs from the active state and immediately submit their
 * SSD gather to an existing bounded LIE I/O queue. row_ids, output, scratch,
 * table, queue and their backing owners remain borrowed until gather release;
 * output remains borrowed through the subsequent PLE H2D transfer as well.
 * `ticket` is written only after queue admission succeeds. row_ids is scratch
 * and may contain a valid plan when admission returns WOULD_BLOCK/resource
 * limit, so callers can retry without changing the active state window. */
lie_status lie_cuda_qwen4exp_ple_stage_submit(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,lie_qwen4exp_ple_table *,lie_io *,
    uint32_t *row_ids,size_t row_id_capacity,
    void *pinned_output,size_t output_bytes,void *scratch,size_t scratch_bytes,
    const lie_io_batch *row_read_io,lie_row_read_stats *,
    lie_cuda_qwen4exp_ple_stage_ticket *,lie_error *);
/* Same transaction, exposing exact bounded-queue backpressure separately
 * from terminal RESOURCE_LIMIT conditions. */
lie_status lie_cuda_qwen4exp_ple_stage_try_submit(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,lie_qwen4exp_ple_table *,lie_io *,
    uint32_t *row_ids,size_t row_id_capacity,
    void *pinned_output,size_t output_bytes,void *scratch,size_t scratch_bytes,
    const lie_io_batch *row_read_io,lie_row_read_stats *,
    lie_cuda_qwen4exp_ple_stage_ticket *,uint32_t *would_block,lie_error *);
/* Join active slot tokens and physical PLE IDs, then submit one bounded SSD
 * gather. PLE row scratch may change on refusal; published joined arrays and
 * ticket change only after their corresponding operation succeeds. */
lie_status lie_cuda_qwen4exp_ple_cohort_stage_try_submit(
    const lie_qwen4exp_gguf *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,lie_qwen4exp_ple_table *,
    lie_io *,int32_t *,uint32_t,uint32_t *,uint32_t,uint32_t *,uint32_t,
    void *,size_t,void *,size_t,const lie_io_batch *,lie_row_read_stats *,
    lie_cuda_qwen4exp_ple_cohort_stage_ticket *,uint32_t *,lie_error *);
/* Bind a successfully taken joined SSD result to the cohort graph. The saved
 * State generations, row IDs, output buffer and I/O ticket must all match.
 * `joined_ids_device` is the DEVICE copy of stage->joined_ids, uploaded on the
 * compute stream with lie_cuda_qwen4exp_cohort_ids_upload before this call.
 * Keep both spans alive through forward completion; on success the graph
 * borrows the device span, never the host staging IDs. */
lie_status lie_cuda_qwen4exp_compute_bind_ple_cohort_stage(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *const *,
    const lie_cuda_qwen_state_ticket *,uint32_t,
    lie_cuda_qwen4exp_decoder_layer *,uint32_t,
    lie_cuda_qwen4exp_ple_cohort_args *,
    const lie_cuda_qwen4exp_ple_cohort_stage_ticket *,const lie_io_result *,
    lie_cuda_span joined_ids_device,uint32_t,lie_error *);

/* After take_ticket reports a successful result, bind its gathered pinned
 * output to the full forward descriptor. This verifies the I/O ticket,
 * request geometry and exact active state generation before changing args.
 * The result slot and output buffer must remain alive through the H2D enqueue;
 * call gather_release only after the transfer has completed. */
lie_status lie_cuda_qwen4exp_compute_bind_ple_stage(
    lie_cuda_qwen4exp_compute_args *,lie_cuda_qwen_state *,
    lie_cuda_qwen_state_ticket,const lie_cuda_qwen4exp_ple_stage_ticket *,
    const lie_io_result *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
