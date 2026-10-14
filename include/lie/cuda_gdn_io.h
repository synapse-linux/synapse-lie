/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_IO_H
#define LIE_CUDA_GDN_IO_H
#include "lie/cuda_gdn_tree.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_IO_ABI 1u
typedef enum { LIE_GDN_IO_FRONT=0, LIE_GDN_IO_BACK=1 } lie_cuda_gdn_io_kind;
typedef enum {
    LIE_GDN_IO_P, LIE_GDN_IO_CONV_TABLE, LIE_GDN_IO_SID, LIE_GDN_IO_WINDOWS,
    LIE_GDN_IO_CONV_W, LIE_GDN_IO_A_LOG, LIE_GDN_IO_DT_BIAS,
    LIE_GDN_IO_Q, LIE_GDN_IO_K, LIE_GDN_IO_V, LIE_GDN_IO_G, LIE_GDN_IO_BETA,
    LIE_GDN_IO_Y, LIE_GDN_IO_NORM_W, LIE_GDN_IO_OUT, LIE_GDN_IO_XS,
    LIE_GDN_IO_BUFFER_COUNT
} lie_cuda_gdn_io_buffer;
typedef struct {
    uint32_t abi_version, struct_bytes, kind, rows, streams, nk, nv;
    float epsilon;
    lie_cuda_gdn_tree_launch launch;
    void *stream;
    lie_cuda_span buffers[LIE_GDN_IO_BUFFER_COUNT];
    /* Immutable HOST span[streams] in CONV_TABLE order; each describes
     * BF16[3,(2*nk+nv)*128]. Front only; back requires exact zero. */
    lie_cuda_span conv_loans;
    uint32_t convention; /* lie_gdn_convention; immutable with weights/state. */
} lie_cuda_gdn_io_args;
typedef struct {
    uint32_t threads, grid_x, grid_y, grid_z, shared_bytes;
    uint64_t conv_bytes, bytes[LIE_GDN_IO_BUFFER_COUNT];
} lie_cuda_gdn_io_sizes;
/* Complete original 128-thread front/back numerical bodies. NK8/NV24 or
 * NK16/NV48, DK=DV=128; -O3/--fmad=false. No ATen types in the C17 boundary.
 * Front P is BF16[rows,C+nv*128+2*nv], C=(2*nk+nv)*128. Q/K are F32;
 * V is BF16; G/BETA F32. Back Y/OUT BF16[rows,nv,128], NORM_W BF16[128],
 * XS F32[rows,nv*4]. Front epsilon is zero; back epsilon is finite positive.
 * Every unused buffer is exactly zero. Layout/validation changes sizes only
 * on success. Caller keeps error/sizes storage separate from all inputs.
 * Owner prepare occurs outside capture; no global CUDA device cache. */
lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *, lie_error *);
lie_status lie_cuda_gdn_io_layout(const lie_cuda_gdn_io_args *, lie_cuda_gdn_io_sizes *, lie_error *);
lie_status lie_cuda_gdn_io_validate(const lie_cuda_gdn_io_args *, lie_cuda_gdn_io_sizes *, lie_error *);
lie_status lie_cuda_gdn_io_guard_validate(const lie_cuda_gdn_io_args *, lie_cuda_span, lie_error *);
/* Owner seals GPU I64 pointers from conv_loans and I32 SID/windows before
 * submission. SID is in [0,streams); each tap is in [0,rows+3): values below3
 * read that stream's convolution history, otherwise P[tap-3]. Each original
 * segment starts a fresh window at its own conv history. This validator checks
 * declared loans, not GPU table contents. Retain sealed tables, HOST descriptors,
 * all readonly/mutable spans and stream until event completion/failure drain.
 * Readonly spans may overlap. Mutable outputs are disjoint from all used
 * operands, each other, pointed convolution states and HOST loan arrays.
 * No allocation, CPU forward, extra thread, host wait or HTTP dependency.
 * Success means submission only; partial failures require owner drain.
 * Guard is immutable aligned device U32[1], disjoint from every used loan.
 * Nonzero skips all operand reads/writes, including pointer-table reads. */
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *, lie_error *);
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *, lie_cuda_span, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
