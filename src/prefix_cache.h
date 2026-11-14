/* SPDX-License-Identifier: MIT */
#ifndef LIE_PREFIX_CACHE_H
#define LIE_PREFIX_CACHE_H
#include "lie/core.h"
#include "lie/state.h"
#include "retention.h"
/* All mutations and transfers use the core device owner. A selected entry is
 * pinned by that synchronous owner interval; clients receive snapshots only.
 * Independent restored sequences never alias the immutable host payload. */
typedef struct { lie_state *state; uint64_t age; lie_retention utility;lie_cache_metadata metadata; } lie_prefix_entry;
typedef struct {
    lie_prefix_entry *entries;
    unsigned capacity;
    uint64_t clock;
    uint32_t sessions;
    lie_prefix_cache_info info;
} lie_prefix_cache;
/* Linux host/cgroup observation only; false means no automatic admission. */
bool lie_cache_ram_host_room(uint64_t retained_bytes,uint64_t *room);
void lie_prefix_cache_init(lie_prefix_cache *,uint64_t budget);
void lie_prefix_cache_clear(lie_prefix_cache *);
/* Admission may decline automatic snapshots when the provider cannot export
 * complete state. Explicit requests still fail at model admission. */
void lie_prefix_cache_auto_unsupported(lie_prefix_cache *);
lie_state *lie_prefix_cache_match_text(lie_prefix_cache *,const char *,size_t,uint32_t,const lie_cache_metadata **);
lie_state *lie_prefix_cache_match_text_scope(lie_prefix_cache *,const char *,size_t,uint32_t,
                                            const unsigned char scope[32],const lie_cache_metadata **);
lie_status lie_prefix_cache_capture_ex(lie_prefix_cache *,lie_sequence *,const int32_t *,size_t,
                                      const lie_cache_metadata *,lie_error *);
/* A generated frontier may keep the longest reusable prompt prefix. Refuse
 * optional retention before eviction when that prefix and the capture cannot
 * coexist. Zero disables protection. This does not pin a job or add a loan. */
lie_status lie_prefix_cache_capture_prompt(lie_prefix_cache *,lie_sequence *,const int32_t *,size_t,
                                          const lie_cache_metadata *,size_t prompt_tokens,uint32_t prompt_flags,lie_error *);
const lie_cache_metadata *lie_prefix_cache_record(lie_prefix_cache *,const lie_state *);
bool lie_prefix_cache_metadata(lie_prefix_cache *,lie_state *,const lie_cache_metadata *);
lie_state *lie_prefix_cache_find(lie_prefix_cache *,const int32_t *,size_t);
void lie_prefix_cache_insert(lie_prefix_cache *,lie_state *);
lie_status lie_prefix_cache_restore(lie_prefix_cache *,lie_sequence *,const int32_t *,
                                    size_t tokens,uint32_t chunk,unsigned *reused,lie_error *);
lie_status lie_prefix_cache_restore_key(lie_prefix_cache *,lie_sequence *,const int32_t *,
                                    size_t tokens,uint32_t chunk,uint32_t flags,unsigned *reused,lie_error *);
lie_status lie_prefix_cache_capture(lie_prefix_cache *,lie_sequence *,const int32_t *,
                                    size_t tokens,lie_error *);
lie_state *lie_prefix_cache_find_scope(lie_prefix_cache *,const int32_t *,size_t,const unsigned char scope[32]);
lie_status lie_prefix_cache_restore_scope(lie_prefix_cache *,lie_sequence *,const int32_t *,size_t,uint32_t,uint32_t,const unsigned char scope[32],unsigned *,lie_error *);
lie_status lie_prefix_cache_capture_scope(lie_prefix_cache *,lie_sequence *,const int32_t *,size_t,const lie_cache_metadata *,size_t,uint32_t,const unsigned char scope[32],lie_error *);
/* In addition to the longest stable prefix, protect an exact complete-input
 * checkpoint during later generated captures. Protection is capture-local;
 * skip the optional capture if the distinct anchors plus it cannot coexist. */
lie_status lie_prefix_cache_capture_anchors_scope(lie_prefix_cache *,lie_sequence *,
    const int32_t *,size_t,const lie_cache_metadata *,size_t,uint32_t,
    size_t complete_tokens,uint32_t complete_flags,const unsigned char scope[32],lie_error *);
#endif
