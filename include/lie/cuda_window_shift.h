/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WINDOW_SHIFT_H
#define LIE_CUDA_WINDOW_SHIFT_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_WINDOW_SHIFT_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes;
    int32_t device;
    uint32_t grid_x,grid_y,grid_z,threads;
} lie_cuda_window_shift_launch;
typedef enum { LIE_WINDOW_SHIFT_NEW,LIE_WINDOW_SHIFT_TABLE,LIE_WINDOW_SHIFT_COUNTS,
               LIE_WINDOW_SHIFT_STARTS,LIE_WINDOW_SHIFT_BUFFER_COUNT } lie_cuda_window_shift_buffer;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint32_t layers,streams,rows,max_rows,channels,taps,row_stride;
    uint64_t layer_stride; /* BF16 elements, preserving original NEW_L. */
    lie_cuda_window_shift_launch launch;
    void *stream;
    lie_cuda_span buffers[LIE_WINDOW_SHIFT_BUFFER_COUNT];
    /* Immutable HOST spans: window span[layers*streams] in layer-major order,
     * kept I32[streams], starts I32[streams+1]. Every window is BF16[taps,C].
     * Owner seals corresponding DEVICE TABLE/COUNTS/STARTS before submission;
     * descriptors and actual allocations remain pinned through event/drain. */
    lie_cuda_span window_loans,kept,starts;
} lie_cuda_window_shift_args;
typedef struct {
    uint32_t threads,grid_x,grid_y,grid_z,padded_taps;
    uint64_t window_bytes;
    uint64_t bytes[LIE_WINDOW_SHIFT_BUFFER_COUNT];
} lie_cuda_window_shift_sizes;
/* Original serial shift_windows(old[L,T,C],new[L,R,W],keep,C).
 * Contiguous State windows and HOST launch values replace the concurrent
 * pointer/count/start tables. max_rows preserves the actual NEW_L pitch.
 * old/new/guard are DEVICE loans on the existing ordered queue. */
typedef struct {
    uint32_t abi_version,struct_bytes,layers,rows,max_rows,keep,channels,taps,row_stride;
    uint64_t layer_stride;
    lie_cuda_window_shift_launch launch;
    void *stream;
    lie_cuda_span old,new_rows;
} lie_cuda_window_shift_serial_args;
lie_status lie_cuda_window_shift_serial_layout(const lie_cuda_window_shift_serial_args *,lie_cuda_window_shift_sizes *,lie_error *);
lie_status lie_cuda_window_shift_serial_validate(const lie_cuda_window_shift_serial_args *,lie_cuda_window_shift_sizes *,lie_error *);
lie_status lie_cuda_window_shift_serial_guard_validate(const lie_cuda_window_shift_serial_args *,lie_cuda_span,lie_error *);
/* One original all-layer copy/barrier/store launch; no table construction,
 * allocation, host synchronization or completion event. Success means queued.
 * The caller retains every State/source/guard loan through actual retirement. */
lie_status lie_cuda_window_shift_serial_enqueue(const lie_cuda_window_shift_serial_args *,lie_error *);
lie_status lie_cuda_window_shift_serial_guard_enqueue(const lie_cuda_window_shift_serial_args *,lie_cuda_span,lie_error *);
/* Pure C17 metadata only: original 256-channel blocks/4 warps and T<=32.
 * The original kernel has no channel-tail mask: channels must be divisible by256.
 * No numerical reads, allocations, CUDA calls or publication. Outputs/error
 * storage must be independent of borrowed inputs. Refused sizes are unchanged. */
lie_status lie_cuda_window_shift_layout(const lie_cuda_window_shift_args *,lie_cuda_window_shift_sizes *,lie_error *);
lie_status lie_cuda_window_shift_validate(const lie_cuda_window_shift_args *,lie_cuda_window_shift_sizes *,lie_error *);
/* Preflight for the original count factory: COUNTS is genuinely absent.
 * Every available HOST/DEVICE/state operand is checked; numerical enqueue
 * still requires full validation with the actual acquired DEVICE counts. */
lie_status lie_cuda_window_shift_factory_validate(const lie_cuda_window_shift_args *,lie_cuda_window_shift_sizes *,lie_error *);
lie_status lie_cuda_window_shift_guard_validate(const lie_cuda_window_shift_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_window_shift_prepare(lie_cuda_window_shift_launch *,lie_error *);
/* GPU-only translation of the complete original _shift_windows copy/barrier:
 * window row j receives [old; new prefix][kept+j]. All loads finish before any
 * in-place store within each channel block. kept=0 preserves every word.
 * One sealed table supports independent context/layer windows. Projection
 * rows are global STARTS[stream]+local row; row/layer pitches are explicit.
 * Guard is immutable DEVICE U32[1], disjoint from every input/state/host loan;
 * nonzero suppresses all operand/table/state reads and writes. Enqueue success
 * is submission only; caller completes/drains every consumer before publish.
 * No allocation, implicit stream, worker, state rollback or CPU fallback. */
lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *,lie_error *);
lie_status lie_cuda_window_shift_guard_enqueue(const lie_cuda_window_shift_args *,lie_cuda_span,lie_error *);
/* The sealed DEVICE destination table and matching HOST window spans use
 * the same layer-major order. Every destination is disjoint from all input
 * windows and the other destinations. Both banks remain borrowed until
 * completion. */
lie_status lie_cuda_window_shift_paired_validate(const lie_cuda_window_shift_args *,
    lie_cuda_span destination_table,lie_cuda_span destination_loans,
    lie_cuda_window_shift_sizes *,lie_error *);
lie_status lie_cuda_window_shift_paired_enqueue(const lie_cuda_window_shift_args *,
    lie_cuda_span destination_table,lie_cuda_span destination_loans,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
