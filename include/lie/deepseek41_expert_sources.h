/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_EXPERT_SOURCES_H
#define LIE_DEEPSEEK41_EXPERT_SOURCES_H
#include "lie/deepseek41_gguf.h"
#include "lie/expert_cache.h"
#include "lie/region_execution.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DEEPSEEK41_EXPERT_SOURCES_ABI 1u
#define LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS 3u
typedef struct lie_deepseek41_expert_sources lie_deepseek41_expert_sources;
typedef struct {
    uint32_t type,block_elements,block_bytes;
    uint64_t rows,columns,bytes;
} lie_deepseek41_expert_source_part_format;
typedef struct {
    lie_deepseek41_expert_source_part_format part[LIE_DEEPSEEK41_EXPERT_SOURCE_PARTS];
} lie_deepseek41_expert_source_format;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t model_domain,file_bytes;
    uint32_t layers,experts_per_layer,top_k,source_count,part_count,representation_count;
    const lie_expert_source *sources;
    const lie_deepseek41_expert_source_format *representations;
    uint64_t routed_encoded_bytes,other_encoded_bytes,descriptor_metadata_bytes;
} lie_deepseek41_expert_sources_info;
/* Creates an immutable model-specific source catalogue from a validated V4.1
 * Flash GGUF header. It duplicates the already-pinned read-only descriptor and
 * copies all ranges/formats; the GGUF reader may close after success. No payload
 * read/map, conversion, worker, cache or device operation occurs. Keep this
 * owner alive until all cache/read/device loans using its ranges have retired.
 * budget prices the single descriptor allocation, not allocator/FD/OS overhead.
 * The caller supplies the immutable nonzero model_domain. Outputs stay
 * unchanged on refusal. */
lie_status lie_deepseek41_expert_sources_open(const lie_gguf_file *,uint64_t model_domain,
    uint64_t descriptor_budget_bytes,lie_deepseek41_expert_sources **,lie_error *);
void lie_deepseek41_expert_sources_close(lie_deepseek41_expert_sources **);
lie_status lie_deepseek41_expert_sources_snapshot(const lie_deepseek41_expert_sources *,
    lie_deepseek41_expert_sources_info *,lie_error *);
/* Bind an owned V4.1 source snapshot into the common-core region resource
 * declaration. admission carries only host/device budgets, topology, cache
 * backend and model-bound seed/resident policy; catalogue/count/parts/domain
 * must be zero so mismatched model data cannot be silently overwritten. The
 * source owner must remain alive through common-core checked close. This is a
 * metadata/resource bridge, not a model provider or numerical executor. */
lie_status lie_deepseek41_region_resources_bind(
    const lie_deepseek41_expert_sources_info *,const lie_region_resources *admission,
    lie_region_resources *out,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
