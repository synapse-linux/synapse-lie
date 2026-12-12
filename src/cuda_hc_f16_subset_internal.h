/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_F16_SUBSET_INTERNAL_H
#define LIE_CUDA_HC_F16_SUBSET_INTERNAL_H
#include "lie/cuda_qwen4exp_weights.h"
#include <string.h>

/* Original HC-down F16 bytes stay resident. This certificate proves only that
 * every source value is finite and exactly BF16-representable, not numerical
 * equivalence of a different MMA kernel. No rounded derivative is produced. */
#define LIE_HC_F16_SUBSET_LIMIT (2u*LIE_QWEN4EXP_Q2_LAYERS+1u)
#define LIE_HC_F16_SUBSET_CHUNK 65536u
#define LIE_HC_F16_SUBSET_BYTES (UINT64_C(10240)*320u*2u)
typedef struct { uint32_t index,eligible; uint64_t bytes; } lie_hc_f16_subset_entry;
typedef struct {
    lie_hc_f16_subset_entry entries[LIE_HC_F16_SUBSET_LIMIT];
    uint32_t count,ready;
    uint64_t source_bytes;
} lie_hc_f16_subset;
typedef struct {
    lie_status (*check)(void *,lie_error *);
    lie_status (*read)(void *,uint32_t,uint64_t,void *,size_t,lie_error *);
} lie_hc_f16_subset_ops;

static inline unsigned lie_hc_f16_subset_value(uint16_t h) {
    const unsigned exponent=(h>>10)&31u,fraction=h&1023u;
    if(exponent==31u)return 0u;
    if(exponent)return !(fraction&7u);
    if(fraction<256u)return 1u;
    return !(fraction&(fraction<512u?1u:3u));
}
/* Transactional publication: failed/changed reads never expose a partial
 * positive certificate. Inexact/nonfinite data is successful inspection and
 * leaves that tensor ineligible for the specialized numerical consumer. */
static inline lie_status lie_hc_f16_subset_prepare(lie_hc_f16_subset *out,
    const lie_hc_f16_subset_entry *entries,uint32_t count,
    unsigned char *scratch,size_t scratch_bytes,
    const lie_hc_f16_subset_ops *ops,void *opaque,lie_error *e) {
    if(!out||!entries||!count||count>LIE_HC_F16_SUBSET_LIMIT||
       !scratch||scratch_bytes<LIE_HC_F16_SUBSET_CHUNK||
       !ops||!ops->check||!ops->read)return LIE_INVALID;
    lie_hc_f16_subset pending={0};
    for(uint32_t i=0;i<count;++i) {
        if(entries[i].bytes!=LIE_HC_F16_SUBSET_BYTES)return LIE_INVALID;
        for(uint32_t j=0;j<i;++j)
            if(entries[j].index==entries[i].index)return LIE_INVALID;
        pending.entries[i]=entries[i];pending.entries[i].eligible=1u;
    }
    lie_status s=ops->check(opaque,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<count;++i) {
        lie_hc_f16_subset_entry *entry=&pending.entries[i];
        for(uint64_t offset=0;offset<entry->bytes;) {
            const uint64_t remaining=entry->bytes-offset;
            const size_t bytes=remaining<LIE_HC_F16_SUBSET_CHUNK?
                (size_t)remaining:LIE_HC_F16_SUBSET_CHUNK;
            s=ops->read(opaque,entry->index,offset,scratch,bytes,e);
            if(s!=LIE_OK)return s;
            for(size_t j=0;j<bytes;j+=2u) {
                const uint16_t h=(uint16_t)(scratch[j]|(uint16_t)scratch[j+1u]<<8);
                entry->eligible&=lie_hc_f16_subset_value(h);
            }
            offset+=bytes;
        }
        pending.source_bytes+=entry->bytes;
    }
    s=ops->check(opaque,e);if(s!=LIE_OK)return s;
    pending.count=count;pending.ready=1u;*out=pending;return LIE_OK;
}
static inline uint32_t lie_hc_f16_subset_has(const lie_hc_f16_subset *p,
    uint32_t index) {
    if(!p||!p->ready||p->count>LIE_HC_F16_SUBSET_LIMIT)return 0u;
    for(uint32_t i=0;i<p->count;++i)
        if(p->entries[i].index==index)return p->entries[i].eligible==1u;
    return 0u;
}
/* Creator-only query binds a certificate to the original immutable resident
 * span and canonical GGUF descriptor. Joined, forged and derived views cannot
 * borrow the certificate of a source tensor. Output is unchanged on failure. */
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_weights_hc_f16_subset(
    const lie_cuda_qwen4exp_tensor_view *,uint32_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
