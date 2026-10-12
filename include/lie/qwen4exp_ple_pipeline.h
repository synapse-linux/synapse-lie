/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_PLE_PIPELINE_H
#define LIE_QWEN4EXP_PLE_PIPELINE_H
#include "lie/qwen4exp_ple_table.h"
#include "lie/read_ahead.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN4EXP_PLE_PIPELINE_SLOTS 4u
typedef struct lie_qwen4exp_ple_pipeline lie_qwen4exp_ple_pipeline;
typedef struct {
    uint32_t max_count,workers;
    uint64_t host_budget_bytes;
} lie_qwen4exp_ple_pipeline_options;
typedef struct {
    uint64_t own_host_bytes,worker_stack_bytes,borrowed_output_bytes;
    size_t output_bytes,scratch_bytes;
    uint32_t background_workers;
} lie_qwen4exp_ple_pipeline_sizes;
typedef struct {
    uint32_t ready,cancelled;
    lie_status status;lie_error error;
    const void *data;size_t bytes;
    lie_row_read_stats stats;
} lie_qwen4exp_ple_pipeline_result;
/* Typed original-GGUF adaptation of Spark's depth-two PLE read-ahead. Keys
 * are exact, copied physical U32 rows. Four exclusive output/scratch slots
 * retain future, current and evicted in-flight reads. The direct queue, table
 * and four pinned output buffers are borrowed through checked close. No
 * payload conversion or CUDA work. Owns one future dispatch lane and at most
 * workers-1 shared gather helpers; the direct lane's worker is external.
 * Whole SSD gathers serialize on the same mutex as the reference controller.
 * host_budget includes owned heap and maximum worker stacks; excludes outputs.
 * Construction admits all memory before starting its dispatch worker. */
lie_status lie_qwen4exp_ple_pipeline_plan(const lie_qwen4exp_ple_table *,
    const lie_qwen4exp_ple_pipeline_options *,lie_qwen4exp_ple_pipeline_sizes *,lie_error *);
/* Offline maximum-count admission from ple_table_plan, before table/FD open.
 * max_count must equal that plan's max_rows. */
lie_status lie_qwen4exp_ple_pipeline_plan_table_sizes(const lie_qwen4exp_ple_table_sizes *,
    const lie_qwen4exp_ple_pipeline_options *,lie_qwen4exp_ple_pipeline_sizes *,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_create(lie_qwen4exp_ple_table *,lie_io *,
    void *const outputs[LIE_QWEN4EXP_PLE_PIPELINE_SLOTS],size_t output_capacity,
    const lie_qwen4exp_ple_pipeline_options *,lie_qwen4exp_ple_pipeline **,lie_error *);
/* accepted=0 is bounded pressure; the caller may skip an optional forecast
 * or retry a current gather after notification. Output pointers stay private
 * until observe returns ready, OK and not cancelled. Release only after all
 * uses, including asynchronous H2D, have completed. */
lie_status lie_qwen4exp_ple_pipeline_prefetch(lie_qwen4exp_ple_pipeline *,
    const uint32_t *,uint32_t,uint32_t *accepted,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_gather(lie_qwen4exp_ple_pipeline *,
    const uint32_t *,uint32_t,lie_read_ahead_ticket *,uint32_t *accepted,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_observe(lie_qwen4exp_ple_pipeline *,
    lie_read_ahead_ticket,lie_qwen4exp_ple_pipeline_result *,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_release(lie_qwen4exp_ple_pipeline *,lie_read_ahead_ticket,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_cancel(lie_qwen4exp_ple_pipeline *,lie_read_ahead_ticket,lie_error *);
lie_status lie_qwen4exp_ple_pipeline_snapshot(lie_qwen4exp_ple_pipeline *,lie_read_ahead_state *,lie_error *);
int lie_qwen4exp_ple_pipeline_fd(const lie_qwen4exp_ple_pipeline *,unsigned kind); /* future/helper0, direct1 */
lie_status lie_qwen4exp_ple_pipeline_drain(lie_qwen4exp_ple_pipeline *,lie_error *);
/* Nonblocking: refuses consumer loans before mutation. Otherwise stops owned
 * producers; INVALID means retain parents/buffers, wait on exposed FDs, drain
 * and retry. Never stops/closes the borrowed direct queue or table. A partial
 * constructor may return a nonnull handle requiring the same retirement. */
lie_status lie_qwen4exp_ple_pipeline_close(lie_qwen4exp_ple_pipeline **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
