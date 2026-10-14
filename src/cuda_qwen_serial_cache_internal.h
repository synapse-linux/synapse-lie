/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_CACHE_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_CACHE_INTERNAL_H
#include "lie/cuda_qwen_serial_cache.h"
typedef struct {uint32_t count,pinned;int32_t *ids;lie_cuda_qwen_serial_kept *kept;} lie_qser_cache_entry;
struct lie_cuda_qwen_serial_cache {
    lie_cuda_qwen_serial *owner;
    lie_cuda_qwen_serial_cache_sizes sizes;
    lie_cuda_qwen_serial_cache_phase phase;
    lie_cuda_qwen_serial_prefill *prefill;
    lie_qser_cache_entry entries[LIE_QSER_KEEP_SERIAL+1];
    uint32_t order[LIE_QSER_KEEP_SERIAL],count,cached,point,closing;
    uint32_t selected,selected_hit,selected_rows;
    int32_t *keys,*openers,*assistant;
    uint8_t *match;
    uint32_t opener_count,opener_capacity,assistant_count;
    lie_cuda_qwen_serial_kept *incoming,*deferred;
    uint64_t lookups,hits,remembers,invalidations;
};
/* Metadata decisions shared by production and focused prepared controls. */
uint32_t lie_qser_cache_longest(const lie_qser_cache_entry *,const uint32_t *,uint32_t,const int32_t *,uint32_t);
uint32_t lie_qser_cache_ancestors(const lie_qser_cache_entry *,const uint32_t *,uint32_t,uint32_t,uint32_t *);
lie_status lie_qser_cache_points(const lie_cuda_qwen_serial_cache_markers *,const int32_t *,uint32_t,uint8_t *,size_t,int64_t [2],uint32_t *,lie_error *);
/* Original generate._resume is outside _decode's prefill timer. The request
 * owner keeps the validated physical prompt and cache exclusive between these
 * two bounded steps; selected lookup adds no State overwrite or DEVICE work. */
lie_status lie_qser_cache_select(lie_cuda_qwen_serial_cache *,const lie_cuda_qwen_serial_cache_prompt *,lie_error *);
lie_status lie_qser_cache_begin_selected(lie_cuda_qwen_serial_cache *,const lie_cuda_qwen_serial_cache_prompt *,lie_error *);
#endif
