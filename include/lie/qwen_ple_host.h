/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PLE_HOST_H
#define LIE_QWEN_PLE_HOST_H
#include "lie/qwen_ple_weights.h"
#include "lie/table_pages.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_ple_host lie_qwen_ple_host;
typedef struct {
    lie_affine4_layout raw;size_t scratch_bytes,own_host_bytes;
    uint64_t mapped_virtual_bytes;uint32_t groups,jobs_capacity;
} lie_qwen_ple_host_sizes;
/* Original HostTable mapped gather: one file mapping per first-use group,
 * repeated rows retained, balanced per-file jobs, gather-then-scatter triplet.
 * Binding/index borrowed through checked creator close; I/O calls allocate
 * nothing and immutable host metadata can be shared by current/future lanes.
 * BF16/FP8/NVFP4 tables instead map each shard's encoded tensors and
 * partition by shard ordinal, exactly as _copy_rows. FP8 applies its scalar
 * through a 256-entry BF16 LUT; NVFP4 decodes low/high E2M1 nibbles with
 * E4M3 block scale and F32 global scale into BF16 selected rows. Plans are
 * metadata-only; virtual bytes are not resident/page-cache bytes. */
lie_status lie_qwen_ple_host_plan(const lie_qwen_ple_weights *,uint32_t count,uint32_t workers,lie_qwen_ple_host_sizes *,lie_error *);
lie_status lie_qwen_ple_host_create(const lie_qwen_ple_weights *,uint32_t workers,uint64_t heap_budget,lie_qwen_ple_host **,lie_error *);
/* Native original HostTable: per shard, map words/scales/biases separately,
 * then the first-use whole file. All views use the read-only shared profile.
 * Gather retains the whole-file views; startup reads/locks use component views.
 * Plans include every mapping owner and page-prefix virtual extent. */
lie_status lie_qwen_ple_host_plan_native(const lie_qwen_ple_weights *,uint32_t count,uint32_t workers,lie_qwen_ple_host_sizes *,lie_error *);
lie_status lie_qwen_ple_host_create_native(const lie_qwen_ple_weights *,uint32_t workers,uint64_t heap_budget,lie_qwen_ple_host **,lie_error *);
/* Actual retained component and whole-file mmap lengths, including partial create.
 * NULL owner reports zero. Creator-only; no page read/residency estimate. */
lie_status lie_qwen_ple_host_mapping_snapshot(const lie_qwen_ple_host *,uint64_t *,lie_error *);
/* Metadata-only whole-table startup envelope, before any map or GPU owner.
 * Uses exactly the same component lengths as page_ranges, without a VLA or
 * planning allocation. Original reader bound is eight per table. */
lie_status lie_qwen_ple_host_page_plan(const lie_qwen_ple_weights *,lie_table_page_sizes *,uint32_t *ranges,lie_error *);
/* Original startup array order: all shard words, then scales, then biases.
 * For NVFP4 these are all code shards followed by all block-scale shards.
 * Returns borrowed component mappings on native owners, or whole-file views
 * on legacy owners, without payload access.
 * Host/mappings remain alive through page reads and checked lock retirement.
 * count==NULL or insufficient range capacity refuses before output writes. */
lie_status lie_qwen_ple_host_page_ranges(const lie_qwen_ple_host *,lie_table_page_range *,uint32_t capacity,uint32_t *count,lie_error *);
/* Same plan from immutable retained groups; avoids regrouping file metadata
 * on the hot current/future reader path. */
lie_status lie_qwen_ple_host_gather_layout(const lie_qwen_ple_host *,uint32_t count,lie_qwen_ple_host_sizes *,lie_error *);
/* Stats source_bytes count duplicate copies. read_calls counts mapped
 * component gather/scatter jobs (three per affine4 job, two per NVFP4 job,
 * one per BF16/FP8 job), not pread syscalls; unique_rows=0 (unknown).
 * Dispatcher admits the full planned job count and drains all invoked work.
 * Output/stats are invalid/unpublished on failure, including post-read stat. */
lie_status lie_qwen_ple_host_gather(const lie_qwen_ple_host *,const uint64_t *ids,uint32_t count,
                                  void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
lie_status lie_qwen_ple_host_close(lie_qwen_ple_host **,lie_error *);
/* Original SSDTable, separately owned buffered RANDOM descriptors per file.
 * No mmap, whole-table prefetch or page lock. Metadata/index are borrowed.
 * Layout uses the same triplet result shape; mapped_virtual_bytes is zero.
 * Shared row reads preserve unique/component-major runs/inverse gather with
 * sixteen batch workers. Creator close requires every reader retired. */
typedef struct lie_qwen_ple_ssd lie_qwen_ple_ssd;
lie_status lie_qwen_ple_ssd_plan(const lie_qwen_ple_weights *,uint32_t count,lie_qwen_ple_host_sizes *,lie_error *);
lie_status lie_qwen_ple_ssd_create(const lie_qwen_ple_weights *,uint64_t heap_budget,lie_qwen_ple_ssd **,lie_error *);
lie_status lie_qwen_ple_ssd_gather_layout(const lie_qwen_ple_ssd *,uint32_t count,lie_qwen_ple_host_sizes *,lie_error *);
lie_status lie_qwen_ple_ssd_gather(const lie_qwen_ple_ssd *,const uint64_t *ids,uint32_t count,
    void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
lie_status lie_qwen_ple_ssd_close(lie_qwen_ple_ssd **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
