/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GDN_H
#define LIE_CUDA_GDN_H
#include "lie/cuda_qmm.h"
#include "lie/gdn_convention.h"
#include "lie/cuda_window_shift.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GDN_ABI 1u
/* Linked numerical implementations, independent of client build flags. */
uint32_t lie_cuda_gdn_ds4_prefill_enabled(void);
uint32_t lie_cuda_gdn_ds4_decode_enabled(void);
typedef enum { LIE_GDN_DECODE=0, LIE_GDN_PREFILL=1, LIE_GDN_REPLAY=2 } lie_cuda_gdn_mode;
/* Contiguous row-major device spans. Dk=Dv=128, C=(2*nk+nv)*128,
 * PW=C+nv*128+2*nv. Projection order: qkv | z | b | a. */
typedef enum {
    LIE_GDN_PROJECTION, /* BF16 [rows,PW] */
    LIE_GDN_CONV_IN,    /* BF16 [3,C] */
    LIE_GDN_CONV_WEIGHT,/* BF16 [C,4] */
    LIE_GDN_STATE_IN,   /* F32 [nv,128,128] */
    LIE_GDN_A_LOG,      /* F32 [nv]: A_log, or folded A for GGUF_TILED */
    LIE_GDN_DT_BIAS,    /* F32 [nv] */
    LIE_GDN_NORM,       /* BF16 [128] */
    LIE_GDN_OUTPUT,     /* BF16 [rows,nv,128] */
    LIE_GDN_SUMS,       /* F32 [rows,nv,4] */
    LIE_GDN_STATE_OUT,  /* F32 [nv,128,128], candidate */
    LIE_GDN_CONV_OUT,   /* BF16 [3,C], candidate */
    LIE_GDN_Q,         /* F32 [rows,nk,128], prefill only */
    LIE_GDN_K,         /* F32 [rows,nk,128] */
    LIE_GDN_V,         /* BF16 [rows,nv,128] */
    LIE_GDN_G,         /* F32 [rows,nv] */
    LIE_GDN_BETA,      /* F32 [rows,nv] */
    LIE_GDN_Y,         /* BF16 [rows,nv,128], prefill only */
    LIE_GDN_BUFFER_COUNT
} lie_cuda_gdn_buffer;
typedef struct { uint32_t abi_version,struct_bytes,sms; int32_t device; } lie_cuda_gdn_launch;
typedef struct {
    uint32_t abi_version,struct_bytes,mode,rows,nk,nv;
    float epsilon;
    lie_cuda_gdn_launch launch;
    void *stream;
    lie_cuda_span buffers[LIE_GDN_BUFFER_COUNT];
    uint32_t convention; /* lie_gdn_convention; immutable with weights/state. */
} lie_cuda_gdn_args;
typedef struct {
    uint32_t channels,projection_width;
    uint64_t bytes[LIE_GDN_BUFFER_COUNT];
} lie_cuda_gdn_sizes;
/* Prepare once on the device owner, outside capture; no process-global cache. */
lie_status lie_cuda_gdn_prepare(lie_cuda_gdn_launch *,lie_error *);
lie_status lie_cuda_gdn_layout(const lie_cuda_gdn_args *,lie_cuda_gdn_sizes *,lie_error *);
lie_status lie_cuda_gdn_validate(const lie_cuda_gdn_args *,lie_cuda_gdn_sizes *,lie_error *);
/* Original serial gdn.chain/replay only. mode is DECODE or REPLAY; CONV_OUT
 * is absent, since forward.commit shifts original convolution windows later.
 * REPLAY also has no projection/CONV_IN. The same numerical chain/replay
 * kernels, saved K/V/G/beta and row order are used without a tail submission.
 * All candidate state/scratch/output loans remain retained until completion.
 * This primitive does not flip State.cur or publish accepted state. */
lie_status lie_cuda_gdn_serial_layout(const lie_cuda_gdn_args *,lie_cuda_gdn_sizes *,lie_error *);
lie_status lie_cuda_gdn_serial_validate(const lie_cuda_gdn_args *,lie_cuda_gdn_sizes *,lie_error *);
lie_status lie_cuda_gdn_serial_guard_validate(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_serial_enqueue(const lie_cuda_gdn_args *,lie_error *);
/* Unlike the generic immutable upstream guard below, the serial DECODE guard
 * is a sticky status word: the chain also ORs its final State/output/sum
 * nonfinite bit into it. REPLAY only reads the word. */
lie_status lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
/* Original prompt _prefill_chain front/chain/back. The caller subsequently
 * shifts State.conv from the projected rows; no candidate tail is produced.
 * A no-cut prompt keeps the entire chunk and flips its recurrent bank after
 * the queued chain. CONV_OUT must be absent. */
lie_status lie_cuda_gdn_serial_prefill_validate(const lie_cuda_gdn_args *,lie_cuda_gdn_sizes *,lie_error *);
lie_status lie_cuda_gdn_serial_prefill_enqueue(const lie_cuda_gdn_args *,lie_error *);
/* Original interior Cut in _prefill_chain: run front once on all rows,
 * chain/back the prefix into the alternate bank, clone its recurrent state
 * and shifted convolution window, then chain/back the suffix into the old
 * bank. The caller owns retained snapshot tensors and shifts the full State
 * convolution window after this call. 0 < row < prompt rows. */
typedef struct {
    uint32_t abi_version,struct_bytes,row;
    lie_cuda_span recurrent,convolution;
    lie_cuda_window_shift_launch shift;
} lie_cuda_gdn_serial_cut;
lie_status lie_cuda_gdn_serial_prefill_cut_validate(const lie_cuda_gdn_args *,
    const lie_cuda_gdn_serial_cut *,lie_error *);
lie_status lie_cuda_gdn_serial_prefill_cut_enqueue(const lie_cuda_gdn_args *,
    const lie_cuda_gdn_serial_cut *,lie_error *);
/* One sequence per call, nk/nv = 16/48 or 8/24. No allocation, host wait or
 * mutation of inputs. Required spans are 16-byte aligned and disjoint; unused
 * spans must be zero. rows=0 is allowed only for replay (copy initial states).
 * Replay consumes a prefix of DECODE's saved K/V/G/BETA, the original projection
 * and original input states. It must not consume PREFILL's different arithmetic.
 * Input/output states cannot alias. Candidates may be published only after
 * successful device completion AND caller numerical/fault validation. Even on
 * partial enqueue failure, keep every span/stream pinned until completion.
 * Finite-value validation and multi-sequence scheduling belong to the caller. */
lie_status lie_cuda_gdn_enqueue(const lie_cuda_gdn_args *,lie_error *);
/* Immutable aligned U32, disjoint from every used operand. Nonzero suppresses
 * all numerical reads and writes, including replay/tail; it is never reset.
 * No implicit status output: caller retains/propagates the upstream outcome.
 * Zero follows the same arithmetic as the ordinary call. */
lie_status lie_cuda_gdn_guard_validate(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
