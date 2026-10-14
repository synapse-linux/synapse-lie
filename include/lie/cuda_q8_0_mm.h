/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_Q8_0_MM_H
#define LIE_CUDA_Q8_0_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_Q8_0_MM_ABI 7u
/* Lossless decode-only Q8 view. The linked packer and consumers share one
 * build layout, reported below. GROUP_MAJOR codes: [K/32,Npad,32];
 * SOURCE_TILE codes: [ceil(N/64),K/32,64,32]. Scales always [K/32,Npad]
 * native F16. Each K64 tile retains two original independent K32 scales.
 * These transient planes must be produced by the linked pack_enqueue;
 * do not persist/exchange them between builds. Raw GGUF stays for prefill. */
typedef enum {
    LIE_CUDA_Q8_PACK_GROUP_MAJOR=0,
    LIE_CUDA_Q8_PACK_SOURCE_TILE=1
} lie_cuda_q8_pack_layout;
lie_cuda_q8_pack_layout lie_cuda_q8_0_pack_layout(void);
/* Linked diagnostic: two K32 groups/stage on supported packed decode. */
uint32_t lie_cuda_q8_0_paired_stage_enabled(void);
typedef struct {
    uint32_t padded_n;
    uint64_t code_bytes,scale_bytes;
} lie_cuda_q8_0_pack_sizes;
lie_status lie_cuda_q8_0_pack_plan(uint32_t n,uint32_t k,
    lie_cuda_q8_0_pack_sizes *,lie_error *);
lie_status lie_cuda_q8_0_pack_enqueue(lie_cuda_span raw,uint32_t n,uint32_t k,
    lie_cuda_span codes,lie_cuda_span scales,void *stream,lie_error *);
/* Original GGML Q8_0 [N,K] blocks (34 bytes per K32), BF16 X[M,stride],
 * F32/BF16 output[M,N]. mode is explicit DECODE/PREFILL regardless of M.
 * The imported DS4 eight-quant/lane raw Q8 dot supports aligned decode M<=8,
 * source XOR reduction and native F16 scales (eight warps/row for N<=1024,
 * K>=4096). BF16 inputs and F32/BF16 outputs retain their loan boundaries.
 * The selected M1 shapes are N2560/K6144 and N320/K10240, based on paired
 * source timings. Other shapes retain signed-integer MMA/F16 group FMAs;
 * a caller-owned partial loan selects source BM16/32/64 decode and ordered
 * cross-CTA split-K: target160 column CTAs, at least eight K32 groups/slice,
 * at most32 slices, with N2560/K6144 overriding split to8. Eligible2..8
 * slices reduce in a hardware cluster for all three row tiles; a supplied
 * loan permits ordered buffered fallback. Without that loan,
 * eligible short shapes retain local two/four-warp splits.
 * Prefill rounds each q*d weight once to BF16 and keeps one unsplit FP32 K
 * chain; it never reads/writes the decode partial loan. N>=128/K64 shapes use
 * the wide source prefill tile even for one-row windows; other shapes retain
 * register/scalar fallbacks with prefill arithmetic. Row/column tail masks,
 * swizzled activations, raw prefetch/register reuse and L2 bands remain.
 * The optional decode-only packed planes reorder exact Q8 code/F16 scale
 * bytes without changing their values; the original GGUF view stays resident.
 * Correctness and performance acceptance are independent for each phase. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,input_stride,output_f32,mode;
    void *stream;
    lie_cuda_span x,weights,output,partials;
    /* Optional complete packed pair, consumed only by K32 decode. */
    lie_cuda_span packed_codes,packed_scales;
} lie_cuda_q8_0_mm_args;
typedef struct {
    uint64_t input_bytes,weight_bytes,output_bytes,partials_bytes;
    uint32_t rows_per_cta,grid_m,grid_n,split_k;
} lie_cuda_q8_0_mm_sizes;
/* Returns the source-policy decode scratch size (prefill uses none). Supply
 * at least4 bytes to select the source row policy when this size is zero.
 * The planner reports zero partials_bytes in PREFILL even with a loan. */
lie_status lie_cuda_q8_0_mm_partial_bytes(uint32_t m,uint32_t n,uint32_t k,
    uint64_t *bytes,uint32_t *split_k,lie_error *);
/* DGX TensorFold QMMF K64 split policy adapted to Q8_0: target192 output
 * CTAs, at least8 K64 groups per slice and up to8 splits. Returns a loan
 * extent accepted by both legacy K32 ABI validation and the K64 decode path;
 * split_k reports the K64 launch split. */
lie_status lie_cuda_q8_0_mm_k64_decode_partial_bytes(uint32_t m,uint32_t n,
    uint32_t k,uint64_t *bytes,uint32_t *split_k,lie_error *);
/* Metadata-only planning/validation. Calls enqueue work on the borrowed stream;
 * buffers and stream must outlive actual completion. No allocation or host wait. */
lie_status lie_cuda_q8_0_mm_plan(const lie_cuda_q8_0_mm_args *,lie_cuda_q8_0_mm_sizes *,lie_error *);
lie_status lie_cuda_q8_0_mm_validate(const lie_cuda_q8_0_mm_args *,lie_cuda_q8_0_mm_sizes *,lie_error *);
/* Eligibility after validation: 4 = four independent output warps/CTA,
 * 8 = eight cooperating warps/output, 0 = Spark fallback. Metadata only;
 * does not validate extents or replace the unchanged conservative loan plan. */
uint32_t lie_cuda_q8_0_mm_ds4_decode_warps(const lie_cuda_q8_0_mm_args *);
/* Automatic phase/shape policy: eligible DS4 warps only for measured winners,
 * otherwise0 (Spark). The complete source kernels remain in numeric tests. */
uint32_t lie_cuda_q8_0_mm_ds4_decode_selected(const lie_cuda_q8_0_mm_args *);
lie_status lie_cuda_q8_0_mm_enqueue(const lie_cuda_q8_0_mm_args *,lie_error *);
/* Explicit adapted DGX K64 Tensor Core decode, including QMMF-shaped splits
 * and clusters. This bypasses default Q8 K32 policy; callers can size ordered
 * partials with lie_cuda_q8_0_mm_k64_decode_partial_bytes. */
lie_status lie_cuda_q8_0_mm_k64_decode_enqueue(const lie_cuda_q8_0_mm_args *,lie_error *);
/* Guarded variant preserves every output byte when the immutable device U32
 * status is nonzero. The guard must be disjoint from all matrix operands. */
lie_status lie_cuda_q8_0_mm_guard_validate(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_cuda_q8_0_mm_sizes *,lie_error *);
lie_status lie_cuda_q8_0_mm_guarded_enqueue(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_q8_0_mm_k64_decode_guarded_enqueue(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
