/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NATIVE_F32_EXACT_INTERNAL_H
#define LIE_CUDA_NATIVE_F32_EXACT_INTERNAL_H
#include "lie/cuda_qwen4exp_weights.h"

/* Optional storage, never a new arithmetic format. Every source FP32 bit must
 * survive expansion of the high16 payload. Raw tensors remain resident. The
 * admitted arena includes holes for inexact tensors; none is exposed. */
#define LIE_NATIVE_F32_EXACT_LIMIT (2u*LIE_QWEN4EXP_Q2_LAYERS)
#define LIE_NATIVE_F32_EXACT_K 2560u
typedef struct {
    uint32_t indices[2],parts,n,eligible;
    uint64_t offset;
} lie_native_f32_exact_entry;
typedef struct {
    lie_native_f32_exact_entry entries[LIE_NATIVE_F32_EXACT_LIMIT];
    uint32_t count,ready;
    uint64_t bytes,max_source_bytes,max_compact_bytes;
    lie_cuda_span allocation;
} lie_native_f32_exact;
/* upload is blocking: staging may be reused/freed immediately on return,
 * including failures. allocate/retire use the model's admitted allocator. */
typedef struct {
    lie_status (*check)(void *,lie_error *);
    lie_status (*read)(void *,uint32_t,void *,size_t,lie_error *);
    lie_status (*allocate)(void *,uint64_t,void **,lie_error *);
    lie_status (*upload)(void *,lie_cuda_span,const void *,lie_error *);
    lie_status (*retire)(void *,lie_cuda_span,lie_error *);
} lie_native_f32_exact_ops;

/* Geometry-only pricing. Exactly N512 router or two N48 GDN children; both
 * are reached original-model shapes. Duplicate source indices are invalid. */
lie_status lie_native_f32_exact_plan(const lie_native_f32_exact_entry *,uint32_t,
    lie_native_f32_exact *,lie_error *);
/* Complete-value certification; nonfinite/inexact entries retain raw fallback.
 * Read/upload/source-check failures publish no view and retain the arena for
 * checked close. No retry, lazy allocation, GPU work or reads during decode. */
lie_status lie_native_f32_exact_prepare(lie_native_f32_exact *,
    const lie_native_f32_exact_ops *,void *,lie_error *);
lie_status lie_native_f32_exact_close(lie_native_f32_exact *,
    const lie_native_f32_exact_ops *,void *,lie_error *);

/* Price from metadata before admission, then certify once on the loaded
 * creator-owned weights before the first graph or inference submission. */
lie_status lie_cuda_qwen4exp_weights_native_f32_price(const lie_qwen4exp_gguf *,
    uint64_t *device_bytes,uint64_t *host_bytes,lie_error *);
lie_status lie_cuda_qwen4exp_weights_native_f32_prepare(lie_cuda_qwen4exp_weights *,
    uint64_t admitted_bytes,uint64_t workspace_debit,lie_error *);

struct lie_cuda_qwen4exp_runtime;
/* A resident optional cache has one runtime owner, including all of its
 * cohort slots. After that owner drains its captures, reclaim returns the
 * original weights to use for all later runtimes on this model. */
lie_status lie_cuda_qwen4exp_weights_native_f32_claim(lie_cuda_qwen4exp_weights *,
    const struct lie_cuda_qwen4exp_runtime *,uint64_t debit,uint32_t *resident,lie_error *);
lie_status lie_cuda_qwen4exp_weights_native_f32_reclaim(lie_cuda_qwen4exp_weights *,
    const struct lie_cuda_qwen4exp_runtime *,lie_error *);
lie_status lie_cuda_qwen4exp_weights_native_f32_release(lie_cuda_qwen4exp_weights *,
    const struct lie_cuda_qwen4exp_runtime *,lie_error *);

/* O(1) creator-owned lookup into the fully prepared original-source table.
 * A zero span means the optional view is not eligible, never rounded data.
 * Output remains unchanged on an identity, lifetime or backend error. */
lie_status lie_cuda_qwen4exp_weights_native_f32_exact(
    const lie_cuda_qwen4exp_tensor_view *,lie_cuda_span *,lie_error *);
#endif
