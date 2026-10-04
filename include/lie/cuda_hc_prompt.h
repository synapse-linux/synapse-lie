/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_PROMPT_H
#define LIE_CUDA_HC_PROMPT_H
#include "lie/cuda_hc.h"
#include "lie/cuda_hc_write_norm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HC_PROMPT_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,upmix;
    lie_cuda_span words,scales,biases;
} lie_cuda_hc_prompt_profile;
/* upmix=1 is an explicit owner-qualified original prompt policy:
 * prefill/rows>=512/D2560/streams4/low320, tiled group32 UP weights.
 * upmix=0 requires empty loans and selects the released HC path.
 * NULL also selects the released path. Old HC APIs retain all intermediates.
 * This explicit prompt entry leaves UP invalid when upmix=1; normed/down/act/
 * inject/mixed/sums retain their existing contracts. No allocation or wait. */
int lie_cuda_hc_prompt_eligible(const lie_cuda_hc_args *);
lie_status lie_cuda_hc_prompt_validate(const lie_cuda_hc_args *,const lie_cuda_hc_prompt_profile *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *,const lie_cuda_hc_prompt_profile *,lie_cuda_span,lie_error *);
/* Additive writeback+readout entry. qualified_write_norm=1 is an explicit
 * owner-qualified original prefill policy, rows>16. H/PSS destinations must
 * connect to the HC, with common geometry/stream. Normalization is consumed
 * once; qualified upmix selection is independent. Zero retains both released
 * entries. Full topology is validated before the first launch. */
int lie_cuda_hc_write_norm_prompt_eligible(const lie_cuda_hc_args *);
lie_status lie_cuda_hc_prompt_block_validate(const lie_cuda_hc_writeback_args *,const lie_cuda_hc_args *,
    const lie_cuda_hc_prompt_profile *,uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *,const lie_cuda_hc_args *,
    const lie_cuda_hc_prompt_profile *,uint32_t,lie_cuda_span,lie_error *);
/* C17 composition validators append these three unique tiled loans to their
 * complete canonical span topology, before any launch. No payload access. */
lie_status lie_cuda_hc_prompt_spans(const lie_cuda_hc_args *,const lie_cuda_hc_prompt_profile *,lie_cuda_span [3],uint64_t [3],lie_error *);
typedef struct {
    uint32_t passed,checked,cached,mismatch,backend_failed;
} lie_cuda_hc_upmix_qualification;
/* Original private seed2639, rows17/32, released projection/mix versus the
 * candidate with/without UP. Uses only caller-admitted scratch/nondefault
 * stream. Blocking preparation only; never called by inference enqueue.
 * Process-lifetime decision per CUDA ordinal; first callers share one check.
 * A mismatch/recoverable enqueue exception chooses released kernels; failed
 * completion remains a backend failure, retaining all caller-owned resources.
 * An undrained device decision rejects subsequent prepares; any pending DMA
 * destination is private process-lifetime storage, separate from publication.
 * No model/random state, additional GPU allocation or inference thread. */
uint64_t lie_cuda_hc_upmix_scratch_bytes(void);
lie_status lie_cuda_hc_upmix_prepare(int device,int major,int minor,uint32_t sms,uint32_t max_threads,
    void *stream,lie_cuda_span scratch,lie_cuda_hc_upmix_qualification *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
