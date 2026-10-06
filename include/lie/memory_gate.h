/* SPDX-License-Identifier: MIT */
#ifndef LIE_MEMORY_GATE_H
#define LIE_MEMORY_GATE_H
#include "lie/cache_storage.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Shared C17 cache admission arithmetic. Mirrors TensorFold's MemoryGate at
 * official pin17c73e189f5e6a5304cda7ea37f086f9c49b4788; no Torch dependency.
 * One creator owns the gate. live/context are borrowed until close; live only
 * observes available bytes and must not mutate or close this gate. The gate
 * allocates metadata only: it neither allocates buffers nor waits for work.
 * Backend/global allocator accounting and slot eviction are separate owners.
 * All byte/counter arguments are nonnegative uint64_t; an unrepresentable
 * cumulative result is rejected without changing state. */
#define LIE_MEMORY_GATE_ABI 1u
typedef struct lie_memory_gate lie_memory_gate;
typedef lie_status (*lie_memory_gate_live)(void *,uint64_t *,lie_error *);
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t room_bytes,reserve_bytes;
    lie_memory_gate_live live;
    void *context;
} lie_memory_gate_options;
typedef struct {
    uint64_t room_bytes,reserve_bytes,held_bytes,waits,ends;
} lie_memory_gate_status;

/* Exact owned metadata allocation, excluding allocator bookkeeping. */
uint64_t lie_memory_gate_metadata_bytes(void);

/* room may be below reserve, as in the original: fits is then false. Initial
 * held/waits/ends are zero. No callback is called during construction. */
lie_status lie_memory_gate_create(const lie_memory_gate_options *,lie_memory_gate **,lie_error *);
/* First tests held+extra <= room-reserve. Only if that succeeds does live run;
 * its available >= extra+reserve is the second test. Errors preserve *out. */
lie_status lie_memory_gate_fits(lie_memory_gate *,uint64_t extra,uint32_t *out,lie_error *);
/* take is accounting, not an implicit fits check. The original alone-growth
 * path can take despite a failed fit. give clamps held to zero. */
lie_status lie_memory_gate_take(lie_memory_gate *,uint64_t extra,lie_error *);
lie_status lie_memory_gate_give(lie_memory_gate *,uint64_t freed,lie_error *);
lie_status lie_memory_gate_count(lie_memory_gate *,uint64_t waits,uint64_t ends,lie_error *);
lie_status lie_memory_gate_snapshot(lie_memory_gate *,lie_memory_gate_status *,lie_error *);
lie_status lie_memory_gate_close(lie_memory_gate **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
