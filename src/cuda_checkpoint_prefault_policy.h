/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_CHECKPOINT_PREFAULT_POLICY_INTERNAL_H
#define LIE_CUDA_CHECKPOINT_PREFAULT_POLICY_INTERNAL_H
#include <stdint.h>
/* Byte-transport envelope, not a public context/cache capacity. Unsupported
 * packets retain the existing copy. Runtime/architecture and completed-state
 * checks remain in the provider. These bounds never admit model inference. */
static inline int lie_checkpoint_prefault_shape(uint32_t kv_bits,uint32_t axes,
    uint32_t capacity,uint32_t max_rows,uint32_t frontier,uint64_t bytes) {
    return kv_bits==8u&&!axes&&capacity&&capacity<=262144u&&max_rows&&max_rows<=2048u&&
        frontier&&frontier<=capacity&&bytes>=UINT64_C(128)*1024u*1024u&&
        bytes<=UINT64_C(5)*1024u*1024u*1024u;
}

/* The Q2 C1 owner opts in only for the measured capture range. */
static inline int lie_checkpoint_prefault_default_shape(uint32_t max_rows,
    uint32_t frontier,uint64_t bytes) {
    return max_rows==2048u&&frontier>=8192u&&frontier<=32768u&&
        bytes<=UINT64_C(1024)*1024u*1024u;
}
#endif
