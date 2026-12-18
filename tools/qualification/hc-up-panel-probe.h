/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_UP_PANEL_H
#define LIE_QUALIFICATION_HC_UP_PANEL_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "hc_up_panel_layout.h"

#if defined(__HIPCC__)
#define LIE_HCP_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_HCP_INLINE static inline
#endif
/* Valid vector indices are 0..409599; return the native half-word offset.
 * The packer writes vector i to packed[i*8..i*8+7]. */
LIE_HCP_INLINE uint32_t lie_hcp_pack_native_vector(uint32_t vector) {
    const uint32_t panel=vector/1024u;
    const uint32_t row=(panel/10u)*256u+(vector%1024u)/4u;
    const uint32_t k=(panel%10u)*32u+(vector%4u)*8u;
    return lie_hc_up_panel_native_element(row,k);
}
#undef LIE_HCP_INLINE

/* Private synthetic surface only. Original and mirror coexist in BOTH arms.
 * No lifetime/model selection or precision conversion is owned here. */
typedef struct { void *data; size_t bytes; } lie_hcp_span;
typedef struct { lie_hcp_span original, packed; } lie_hcp_pack;
enum { LIE_HCP_ORIGINAL, LIE_HCP_PACKED, LIE_HCP_LOW, LIE_HCP_RES,
       LIE_HCP_SCALES, LIE_HCP_GAMMA, LIE_HCP_MIX, LIE_HCP_HALF,
       LIE_HCP_Q8, LIE_HCP_INJECT_W, LIE_HCP_INJECT, LIE_HCP_COUNT };
enum { LIE_HCP_DEFERRED, LIE_HCP_VIEW };
/* The third variant reuses the resident weight panel. It only emits a
 * packed activation for Grid4 and alpha/beta on the producing stream. */
enum { LIE_HCP_NATIVE, LIE_HCP_RESIDENT, LIE_HCP_SSM_PANEL };
typedef struct {
    uint32_t rows, kind;
    bool inject;
    lie_hcp_span span[LIE_HCP_COUNT];
} lie_hcp_binding;

static inline bool lie_hcp_ranges_valid(const lie_hcp_span *spans,
                                        const size_t *need, unsigned count) {
    for (unsigned i=0; i<count; ++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if (!need[i]) {
            if (p || spans[i].bytes) return false;
            continue;
        }
        if (!p || p%16 || spans[i].bytes<need[i] ||
            p>UINTPTR_MAX-spans[i].bytes) return false;
        for (unsigned j=0; j<i; ++j) {
            if (!need[j]) continue;
            uintptr_t q=(uintptr_t)spans[j].data;
            if (p<q+spans[j].bytes && q<p+spans[i].bytes) return false;
        }
    }
    return true;
}
static inline bool lie_hcp_pack_valid(const lie_hcp_pack *b) {
    if (!b) return false;
    const lie_hcp_span spans[2]={b->original,b->packed};
    const size_t need[2]={LIE_HC_UP_PANEL_BYTES,LIE_HC_UP_PANEL_BYTES};
    return lie_hcp_ranges_valid(spans,need,2);
}
static inline bool lie_hcp_valid(const lie_hcp_binding *b) {
    if (!b || b->rows<96 || b->rows>2049 || b->kind>LIE_HCP_VIEW ||
        (b->inject && b->kind!=LIE_HCP_DEFERRED)) return false;
    const size_t n=b->rows;
    const size_t need[LIE_HCP_COUNT]={LIE_HC_UP_PANEL_BYTES,LIE_HC_UP_PANEL_BYTES,
        n*320*2,n*10240*4,n*4*4,10240*4,n*2560*4,n*2560*2,
        b->kind==LIE_HCP_VIEW?((n+15)/16)*80*576:0,
        b->inject?4u*10240u*4u:0u,b->inject?n*12*4:0};
    return lie_hcp_ranges_valid(b->span,need,LIE_HCP_COUNT);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hcp_pack(const lie_hcp_pack *,void *stream);
bool lie_qualify_hcp_submit(const lie_hcp_binding *,unsigned variant,void *stream);
/* Internal launch hooks; C17 entry validates before any enqueue. */
bool lie_qualify_hcp_launch_pack(const lie_hcp_pack *,void *stream);
bool lie_qualify_hcp_launch_deferred(const lie_hcp_binding *,unsigned,void *stream);
bool lie_qualify_hcp_launch_view(const lie_hcp_binding *,unsigned,void *stream);
const void *lie_qualify_hcp_function(unsigned kind,unsigned variant);
const void *lie_qualify_hcp_pack_function(void);
#ifdef __cplusplus
}
#endif
#endif
