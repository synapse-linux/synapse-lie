/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_MASK_OBSERVER_H
#define LIE_QUALIFY_ATTENTION_MASK_OBSERVER_H
#include "attention-mask-union.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private single-executor diagnostic, not a serving/concurrency contract.
 * Start/finish require quiescent callers. One selected lease owns the buffers
 * until complete; a foreign/stale callback fails without releasing that lease.
 * Every numerical entry must still return its original enqueue/refusal value. */
typedef struct {
    uint32_t rows,mask_words,layers,depth_count,depths[4];
} lie_attn_mask_config;
typedef struct {
    uintptr_t q,gate,k,v,mask,out,stream;
    uint32_t rows,start,mask_words,heads,kv_heads,dim,ratio;
    bool last_only;
} lie_attn_mask_view;
typedef struct {
    uint64_t sequence;
    lie_attn_mask_view view;
    uint32_t depth_index,ordinal,groups;
    size_t mask_bytes,count_entries;
    uint32_t *before,*after,*counts;
} lie_attn_mask_ticket;
enum {
    LIE_ATTN_MASK_SCOPE=1,LIE_ATTN_MASK_OWNER,LIE_ATTN_MASK_TOKEN,
    LIE_ATTN_MASK_LAUNCH,LIE_ATTN_MASK_TRANSPORT,LIE_ATTN_MASK_CHANGED,
    LIE_ATTN_MASK_GUARD,LIE_ATTN_MASK_IO,LIE_ATTN_MASK_INCOMPLETE,
    LIE_ATTN_MASK_MODULE
};
enum {
    LIE_ATTN_MASK_WAIT_ORIGINAL=1,LIE_ATTN_MASK_ORIGINAL_SEEN,
    LIE_ATTN_MASK_WAIT_COUNTER,LIE_ATTN_MASK_COUNTER_SEEN
};
enum { LIE_ATTN_MASK_GUARD_WORD=0x5ca17eed };
lie_attn_mask_config lie_attn_mask_production_config(void);
bool lie_attn_mask_start(const char *directory,lie_attn_mask_config config);
bool lie_attn_mask_enabled(void);
bool lie_attn_mask_begin(lie_attn_mask_view view,lie_attn_mask_ticket *out);
bool lie_attn_mask_current(lie_attn_mask_ticket *out,unsigned *phase);
void lie_attn_mask_fail(unsigned error);
bool lie_attn_mask_original(uint64_t token,uintptr_t function,
    lie_attn_mask_view actual,uint32_t first_group,const unsigned grid[3],
    const unsigned block[3],size_t lds,bool symbol_ok,int actual_launch_status);
bool lie_attn_mask_expect_counter(uint64_t token,uintptr_t device_output);
bool lie_attn_mask_counter(uint64_t token,uintptr_t function,
    uintptr_t mask,uintptr_t output,lie_diag_attention_union_plan plan,
    const unsigned grid[3],const unsigned block[3],size_t lds,
    bool symbol_ok,int actual_launch_status);
bool lie_attn_mask_complete(uint64_t token,int actual_transport_status);
/* Preserves a nonzero client result; only a successful client can become1.
 * An outstanding lease is refused without freeing its borrowed buffers. */
int lie_attn_mask_finish(int actual_client_exit);
unsigned lie_attn_mask_error(void);
/* Implemented by the host-only HIP bridge. No implicit preload or launch. */
bool lie_attn_mask_capture_modules(const char *directory);
#ifdef __cplusplus
}
#endif
#endif
