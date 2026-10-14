/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_SAMPLE_H
#define LIE_CUDA_QWEN_SERIAL_SAMPLE_H
#include "lie/cuda_qwen_serial_cache.h"
#include "lie/cuda_sampling_streams.h"
#include "lie/cuda_grammar_mask.h"
#include "lie/cuda_logprob_capture.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_sample lie_cuda_qwen_serial_sample;
typedef enum {
    LIE_QSS_IDLE,LIE_QSS_FORWARD,LIE_QSS_MASK,LIE_QSS_SAMPLE,
    LIE_QSS_CAPTURE_BEGIN,LIE_QSS_CAPTURE,LIE_QSS_COMMIT,LIE_QSS_ADVANCE,
    LIE_QSS_RETIRE_FIRST,LIE_QSS_DONE,LIE_QSS_FAILED
} lie_cuda_qwen_serial_sample_phase;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_draft_sampling sampling; /* Original immutable single-engine profile. */
    lie_grammar_constraint *grammar; /* Fresh original reply constraint; borrowed/held. */
    lie_probabilities *probabilities; /* Borrowed/held; exclusive with grammar. */
    const lie_cuda_logprob_lse_bundle *logprob_lse; /* Outlives checked close. */
} lie_cuda_qwen_serial_sample_options;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,remaining,stop_eos,speculative;
    const int32_t *tokens; /* pending followed by actual serial draft chain */
} lie_cuda_qwen_serial_sample_window;
typedef struct {
    uint32_t rows,kept,emitted,first;
    const int32_t *tokens; /* completed physical picks[:kept], borrowed */
    lie_cuda_completion_ticket point; /* before main commit, never a final fence */
} lie_cuda_qwen_serial_sample_result;
typedef struct {
    lie_cuda_qwen_serial_sample_phase phase;
    uint32_t rows,kept,emitted,first,borrowed,poll_required,closing;
    uint64_t rounds,first_tokens,device_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_serial_sample_status;
/* Shared C17 actual first-token/main-round consumer owner, no HTTP/Stream or
 * MultiDecoder policy. Creates original sample_rows profiles (single1 for ALL
 * main windows), optional per-constraint CUDA mask and original raw capture.
 * Existing model queue/completion only. Every startup private reservation is
 * charged to the serial family before construction; failed partial owners
 * retain that reservation. Runtime/XGrammar unknown bytes stay separate.
 * Fresh borrowed grammar/collector and immutable LSE outlive checked close.
 * Profiles are source WIP: original SDK/full-path parity is not established. */
lie_status lie_cuda_qwen_serial_sample_create(lie_cuda_qwen_serial *,const lie_cuda_qwen_serial_sample_options *,lie_cuda_qwen_serial_sample **,lie_error *);
/* First-token entry accepts exactly one current READY cache/prefill owner.
 * Mask(None) -> sample at len(prompt) -> direct raw capture -> advance -> final
 * remember/retirement. Prefill clones stay alive for subsequent initial draft. */
lie_status lie_cuda_qwen_serial_sample_first(lie_cuda_qwen_serial_sample *,lie_cuda_qwen_serial_cache *,lie_cuda_qwen_serial_prefill *,lie_error *);
/* One real main round. Speculative windows run original Constraint._window
 * on parents[-1,0,...] and trim BEFORE forward; serial1 uses mask(None) AFTER
 * forward. Sampling uses absolute State.pos+1+r. Keep stops on draft mismatch
 * or EOS; capture uses logits[:min(keep,remaining)] DIRECTLY before commit;
 * grammar advances ALL sampled[:keep], including original output overshoot.
 * No added HOST frontier, inference thread, queue or completion event. */
lie_status lie_cuda_qwen_serial_sample_begin(lie_cuda_qwen_serial_sample *,const lie_cuda_qwen_serial_sample_window *,lie_error *);
/* One bounded original control/model/consumer transition. Waits use existing
 * PLE wakes, stage poll deadline and original sampler/capture bridge FDs. */
lie_status lie_cuda_qwen_serial_sample_step(lie_cuda_qwen_serial_sample *,lie_error *);
/* DONE only. HOST result loan prevents next begin/close until release. This
 * API supplies no residual DEVICE loan; future draft owner must retain its
 * actual prefill/main producer before advancing the model scratch. */
lie_status lie_cuda_qwen_serial_sample_result_get(lie_cuda_qwen_serial_sample *,lie_cuda_qwen_serial_sample_result *,lie_error *);
/* Return only the HOST result loan; keep the completed producer available to
 * the original draft/decode. release below also rearms the sampler to IDLE. */
lie_status lie_cuda_qwen_serial_sample_unborrow(lie_cuda_qwen_serial_sample *,lie_error *);
lie_status lie_cuda_qwen_serial_sample_release(lie_cuda_qwen_serial_sample *,lie_error *);
lie_status lie_cuda_qwen_serial_sample_snapshot(lie_cuda_qwen_serial_sample *,lie_cuda_qwen_serial_sample_status *,lie_error *);
/* Fault/cancellation: retire only these concrete consumers, then drain the
 * original serial owner. No foreign frontier, process or queue is retired.
 * Failed abort/close preserves exact handles, holds and reservations. */
lie_status lie_cuda_qwen_serial_sample_abort(lie_cuda_qwen_serial_sample *,lie_error *);
lie_status lie_cuda_qwen_serial_sample_close(lie_cuda_qwen_serial_sample **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
