/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_COLLECTIVE_H
#define LIE_CUDA_QWEN_COLLECTIVE_H
#include "lie/cuda_qwen_slots.h"
#include "lie/qwen_ple_pipeline.h"
#include "lie/qwen_request_policy.h"
#include "lie/memory_live.h"
#include "lie/prompt_policy.h"
#include "lie/draft.h"
#include "lie/draft_accept.h"
#include "lie/cuda_draft_packet.h"
#include "lie/cuda_sampling_streams.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_COLLECTIVE_ABI 2u
typedef struct lie_cuda_qwen_collective lie_cuda_qwen_collective;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,depth,prefill_rows,capacity,kv_bits;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_collective_options;
typedef struct {
    lie_cuda_qwen_slots_layout slots;
    uint64_t device_bytes,pinned_bytes,metadata_bytes,temporary_bytes;
} lie_cuda_qwen_collective_sizes;
typedef struct {
    uint32_t slot,prefill,rows,logits;
    const int32_t *tokens;
} lie_cuda_qwen_collective_window;
typedef struct {
    uint32_t slot,rows;
    const int32_t *next_tokens;
} lie_cuda_qwen_collective_absorb;
typedef enum {
    LIE_QCOL_IDLE,LIE_QCOL_IO,LIE_QCOL_RUNNABLE,LIE_QCOL_DEVICE,
    LIE_QCOL_READY,LIE_QCOL_COMMIT,LIE_QCOL_FAILED,
    LIE_QCOL_DRAFT_STAGE,LIE_QCOL_DRAFT_DEVICE,LIE_QCOL_DRAFT_PICKS,
    LIE_QCOL_SAMPLING,LIE_QCOL_SAMPLED,
    LIE_QCOL_RESUME_STAGE,LIE_QCOL_RESUME_DEVICE,LIE_QCOL_GRAMMAR,
    LIE_QCOL_PROMPT_CANCEL,LIE_QCOL_PROMPT_DRAIN
} lie_cuda_qwen_collective_phase;
typedef struct {
    lie_cuda_qwen_collective_phase phase;
    uint32_t layer,decode_rows,prefill_rows,logits_rows[2];
    lie_cuda_span logits[2]; /* DECODE then PREFILL, valid only at READY. */
    uint32_t positions[16];
    uint64_t rounds,mixed_layers,moe_launches;
} lie_cuda_qwen_collective_status;
/* Additive snapshot: existing collective status layout remains unchanged.
 * Failed selected prompt slots remain visible until each one is reset. */
typedef struct {
    uint32_t failed_prompt_mask;
    lie_status prompt_failure_status;
    lie_error prompt_failure_error;
} lie_cuda_qwen_collective_prompt_failure;
typedef struct {
    uint32_t detached_mask,rows[16];
    uint64_t device_bytes,peak_device_bytes,detached,restored,copy_submissions,copy_bytes;
} lie_cuda_qwen_collective_replay_status;
/* Accepted GDN operand preservation for omitted/waiting streams. Copies only
 * exact preceding K/V/G/beta bits on the existing queue; resumed prefixes return
 * to the same original tree, with no eager recurrent fold or extra worker/event.
 * All-selected ordinary rounds submit no preservation copy/allocation. Snapshot
 * distinguishes current retained DEVICE loans from submitted copy counters;
 * neither proves completion or GPU arithmetic/performance parity. */
lie_status lie_cuda_qwen_collective_replay_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_replay_status *,lie_error *);
/* Additive request/resource snapshot; existing structure layouts are unchanged.
 * ABI2 requires request admission before windows; ABI1 options safely refuse. */
typedef struct {
    lie_qwen_request_policy_status policy;
    lie_qwen_request_slot_status slots[16];
    uint32_t capacities[16],prompt_rows[16],output_limits[16],ended_mask;
} lie_cuda_qwen_collective_admission_status;
typedef struct {
    lie_prompt_policy_timing timing;
    double decode_share;
    uint64_t passed[16],timed_round;
    uint32_t background[16],row_limit;
} lie_cuda_qwen_collective_prompt_status;
/* TensorFold's one-queue compute/compute_mixed path over the actual shared
 * Buffers, Scratch and State owners. Text/affine4/BF16-or-KV8, world1.
 * MTP and vision algorithms remain separate. No HTTP or per-request worker.
 * Planning touches metadata only. DEVICE includes original states/caches and
 * the peak exact-row prefill temporaries; it is not physical-memory evidence. */
lie_status lie_cuda_qwen_collective_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_collective_options *,lie_cuda_qwen_collective_sizes *,lie_error *);
/* Current admitted private reservations, including later sampling/logprob/
 * grammar owners. These are plans, not actual allocator segment overhead or
 * model memory-fit evidence. Refusal leaves the output unchanged. */
lie_status lie_cuda_qwen_collective_sizes_get(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_sizes *,lie_error *);
lie_status lie_cuda_qwen_collective_create(lie_cuda_qwen_weights *,lie_cuda_memory *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_collective_options *,lie_cuda_qwen_collective **,lie_error *);
/* Explicit original memory-reserve selection. The legacy constructor uses
 * default memory-live options. Both capture live room after shared startup,
 * before numerical preparation, and enable the shared original cache policy.
 * No environment access in the core. capacity is the physical cache limit. */
lie_status lie_cuda_qwen_collective_create_with_memory(lie_cuda_qwen_weights *,lie_cuda_memory *,lie_io *,lie_qwen_ple_pipeline *,const lie_cuda_qwen_collective_options *,const lie_memory_live_options *,lie_cuda_qwen_collective **,lie_error *);
/* IDLE only. Original LIFO slot acquisition, count clipping and full-prompt
 * growth (prompt+depth+2). accepted0 means memory/slot pressure; slot and
 * output_limit stay unchanged. Alone growth follows the original bypass.
 * A successful request owns the returned physical slot until reset/termination.
 * Empty prompts are outside this text-forward entry. */
lie_status lie_cuda_qwen_collective_admit(lie_cuda_qwen_collective *,uint32_t prompt_rows,uint32_t requested_outputs,uint32_t *slot,uint32_t *output_limit,uint32_t *accepted,lie_error *);
/* Full original text/prefix admission. Copies immutable physical prompt IDs
 * and caller-computed message-start points. Points are sorted/unique and
 * filtered by the original begin+256 <= point < max(1,prompt_rows-1) rule.
 * draft enables remembered prompt states even when this model has no MTP;
 * actual MTP absorption requires a resident head. The bounded original
 * default keeps eight prefixes, with longest-match, busy/longer-State fork,
 * LIFO free slots, complete pooled blocks and same-queue snapshot restore.
 * cached reports the main prefix length, never extra generated output.
 * A successful cached admission can enter RESUME_STAGE/RESUME_DEVICE;
 * step/fd must retire it to IDLE before another admission or forward. No new
 * worker/queue, CPU forward or SSD cache is involved. Existing length-only
 * admission retains its uncached behavior and public layout. */
typedef struct {
    uint32_t abi_version,struct_bytes,prompt_rows,requested_outputs,draft,point_count;
    const int32_t *prompt;
    const uint32_t *points;
} lie_cuda_qwen_text_request;
lie_status lie_cuda_qwen_collective_admit_text(lie_cuda_qwen_collective *,const lie_cuda_qwen_text_request *,uint32_t *slot,uint32_t *output_limit,uint32_t *cached,uint32_t *accepted,lie_error *);
/* Between retired rounds, before selecting windows: original oldest-first
 * cache growth and newest-stream termination on pressure. Admission snapshot
 * identifies waiting/ended slots. Waiting pending operands still require
 * retirement before peers can reuse shared scratch; suspension is not yet
 * qualified by this collective entry. begin retains its full-cohort refusal.
 * This operation adds no worker, wait or compute queue. */
lie_status lie_cuda_qwen_collective_make_room(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_cuda_qwen_collective_admission_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_admission_status *,lie_error *);
/* Original prompt pass selection lives in the core, shared by every client.
 * Read-only selection uses actual admitted positions, stable arrival order,
 * foreground/shortest priority and the eight-pass starvation guard. The live
 * row bound is2048; idle passes use the configured workspace. No token loan
 * is returned: client attaches each selected piece's physical prompt IDs.
 * begin advances passed only for an actual nonempty submitted prompt pass. */
lie_status lie_cuda_qwen_collective_prompt_select(lie_cuda_qwen_collective *,lie_prompt_policy_piece *,uint32_t capacity,uint32_t *count,lie_error *);
/* Runnable LIVE slots in original stream-dictionary insertion order: the
 * prompt pieces' completed join order, which can differ from request arrival.
 * Read-only; excludes done/waiting requests and preserves outputs on refusal. */
lie_status lie_cuda_qwen_collective_decode_select(lie_cuda_qwen_collective *,uint32_t *slots,uint32_t capacity,uint32_t *count,lie_error *);
/* IDLE metadata selection. Share defaults0; background defaults0 on admission.
 * Caller reports actual completed decode-round duration, before joining new
 * prompt outputs, once per round. Standalone prompt passes do not update the
 * original EWMA. These operations add no worker, wait or device submission. */
lie_status lie_cuda_qwen_collective_prompt_share(lie_cuda_qwen_collective *,double,lie_error *);
lie_status lie_cuda_qwen_collective_prompt_background(lie_cuda_qwen_collective *,uint32_t slot,uint32_t background,lie_error *);
lie_status lie_cuda_qwen_collective_prompt_timed(lie_cuda_qwen_collective *,uint64_t duration_ns,lie_error *);
lie_status lie_cuda_qwen_collective_prompt_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_prompt_status *,lie_error *);
/* Copies token metadata and starts sparse PLE futures. Each slot occurs once;
 * prompt pieces total at most prefill_rows; decode at most depth+1 per slot.
 * Slots must first be admitted. Existing pending streams must all join the
 * next decode cohort. Tokens and
 * caller windows may be released after return. Cache growth is queue ordered. */
lie_status lie_cuda_qwen_collective_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,lie_error *);
/* Original ordering: submit every selected prompt's optional next-piece
 * read-ahead before gathering the current prompt batch; mixed decode gathers
 * first, as original. Copies/hashes caller tokens
 * during this call; no retained future token loan. Bounded cache refusal is
 * harmless. Geometry refusal before submission preserves the idle owner. */
lie_status lie_cuda_qwen_collective_begin_prefetched(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,const lie_cuda_qwen_collective_window *,uint32_t,lie_error *);
/* Original prompt MTP absorb, selected explicitly by the shared controller.
 * Each absorb follows a selected prompt in the same order, with its shifted
 * next-token IDs: all piece rows when unfinished (including one lookahead),
 * or piece rows-1 at prompt end. One-row endings need no absorb. Tokens are
 * copied before return. Every unfinished PLE prompt piece needs a forecast,
 * following begin_prefetched's rule; completed pieces need none.
 * Saves main last streams, stages and runs MTP without logits before the
 * existing candidate completion/commit; accepted MTP positions publish only
 * after checked commit. This is not chained drafting or prefix restoration. */
lie_status lie_cuda_qwen_collective_begin_absorbing(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,const lie_cuda_qwen_collective_window *,uint32_t,const lie_cuda_qwen_collective_absorb *,uint32_t,lie_error *);
/* Saved prompt residual row, only for the current absorbing round, at READY
 * or committed IDLE. The same-queue loan expires at next begin/reset/room/close;
 * caller must retire its consumers before those operations. Refusal leaves
 * the output unchanged. No device readback or new completion is added. */
lie_status lie_cuda_qwen_collective_prompt_last(lie_cuda_qwen_collective *,uint32_t,lie_cuda_span *,lie_error *);
/* Accepted independent MTP frontier; candidates and failed work do not
 * publish this value. Refusal leaves the output unchanged. */
lie_status lie_cuda_qwen_collective_mtp_position(lie_cuda_qwen_collective *,uint32_t,uint32_t *,lie_error *);
typedef struct {
    uint32_t slot,remaining_outputs,copy_count;
    const int32_t *copy_tokens;
} lie_cuda_qwen_collective_draft_request;
typedef struct {
    uint32_t count,vocabulary;
    const lie_draft_chain_pick_row *rows;
    lie_cuda_span logits; /* Completed contiguous BF16 head rows; DEVICE only. */
} lie_cuda_qwen_collective_draft_view;
/* Original _draft_all binding after a retired main decode commit, once per
 * round after checked original verification. Uses completed sampled token
 * IDs for keep operands, with residuals from the main STREAMS slice. Original
 * gdn_multi.keep row indices belong to held recurrent State only. Owns supplied
 * copy continuations; remaining_outputs is count minus already delivered out,
 * before this round's new outputs. No verified tokens are published here.
 * step stages/computes each MTP cohort on the same queue and queries the
 * existing completion. No CPU numerical forward or extra worker is used. */
lie_status lie_cuda_qwen_collective_draft_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_draft_request *,uint32_t,double confidence,lie_error *);
/* IDLE admission, once per owner, before drafting. Copies per-physical-slot
 * sampling settings, owns the original default draft map and packet buffers,
 * queries all CUB cohort plans outside inference, and accounts remaining
 * collective budgets. Subsequent draft step automatically produces/samples
 * small packets before the EXISTING completion frontier; clients need no
 * numerical picker or extra wait. Legacy unprepared metadata entry remains.
 * Sampling reconfiguration and request-level speculative acceptance are still
 * separate. Construction failures retain a poisoned owner for checked close. */
lie_status lie_cuda_qwen_collective_draft_prepare(lie_cuda_qwen_collective *,const lie_draft_sampling *,uint32_t,lie_error *);
/* Startup after draft_prepare, before any admitted request. Admits the
 * distinct Engine.sample_draft packet with the same immutable profiles/map.
 * Whole-vocabulary initial top_k0 is separate from MultiDecoder._picks.
 * Also admits original confidence0 sample_mapped with resident DEVICE IDs. */
lie_status lie_cuda_qwen_collective_initial_draft_prepare(lie_cuda_qwen_collective *,lie_error *);
/* Original initial draft after checked prompt commit and
 * first-token Stream.take. Requires begin_absorbing (including zero absorb
 * rows at a one-token ending). count includes that first token; step absorbs
 * it with the saved residual and uses SERIAL MTP attention, then returns
 * bounded unverified proposals. Once per slot per current prompt round.
 * Confidence0 uses original BF16 greedy or values-before-mapped-IDs sampling;
 * positive confidence selects the distinct LSE/candidate packet producer. */
lie_status lie_cuda_qwen_collective_initial_draft_begin(lie_cuda_qwen_collective *,uint32_t slot,int32_t first,uint32_t count,double confidence,lie_error *);
/* DRAFT_PICKS only. Rows preserve original logit/residual/absolute-position
 * selection, including copy-filtered peers. Caller must produce original GPU
 * topk/max/logsumexp packets and complete their copies before choosing picks.
 * This entry exposes DEVICE logits, never a full-row HOST fallback. Loans
 * expire at draft_picked/next main begin/reset/room/close. */
lie_status lie_cuda_qwen_collective_draft_get(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_draft_view *,lie_error *);
/* DRAFT_PICKS only; physical token/confidence cohort, in get's row order.
 * Invalid inputs preserve the ready cohort. Success selects the next bounded
 * stage or completes unverified proposals; it does not accept model outputs. */
lie_status lie_cuda_qwen_collective_draft_picked(lie_cuda_qwen_collective *,const lie_draft_pick *,uint32_t,lie_error *);
/* IDLE after a completed draft round. Borrowed proposal metadata expires at
 * next begin/reset/room/close. Includes checked completed MTP frontiers, not
 * verified output. GPU packet producer and speculative acceptance are separate. */
lie_status lie_cuda_qwen_collective_draft_results(lie_cuda_qwen_collective *,const lie_draft_chain_result **,uint32_t *,lie_error *);
/* IDLE or IO/RUNNABLE: original read-ahead metadata for selected unfinished prompt
 * segments only. Read-only, no I/O submission or scheduling credit consumed.
 * The client attaches source token IDs before calling prefetch. */
lie_status lie_cuda_qwen_collective_prompt_forecast(lie_cuda_qwen_collective *,lie_prompt_policy_piece *,uint32_t capacity,uint32_t *count,lie_error *);
/* Optional read-ahead for the next prompt batch. Hashes use the full current
 * AR window as the forecast accepted history; reads remain keyed and harmless
 * on cancellation. No state mutation or extra gather pool. accepted=0 means
 * the bounded future cache declined speculative I/O, not an inference error. */
lie_status lie_cuda_qwen_collective_prefetch(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,uint32_t *accepted,lie_error *);
/* Prompt-only selected pass: submit next-piece PLE read-ahead before waiting
 * on the prior prompt staging event. Current/future window arrays and tokens
 * remain immutable until the matching begin_prefetched/absorbing call. An I/O
 * failure is retained for that begin to fail all selected prompt pieces as
 * Python _pass does; malformed caller inputs still return an error here. */
lie_status lie_cuda_qwen_collective_prompt_read_ahead(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *current,uint32_t current_count,const lie_cuda_qwen_collective_window *future,uint32_t future_count,lie_error *);
/* Bounded progress: stage ready I/O, embed, one complete mixed decoder layer,
 * finish, or query an actual completion frontier. IO/DEVICE return immediately
 * while incomplete. Use the shared pipeline wake plus completion fd/watchdog.
 * READY exposes completed logits, not accepted state. */
lie_status lie_cuda_qwen_collective_step(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_cuda_qwen_collective_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_status *,lie_error *);
lie_status lie_cuda_qwen_collective_prompt_failure_snapshot(lie_cuda_qwen_collective *,lie_cuda_qwen_collective_prompt_failure *,lie_error *);
/* Before beginning another cohort, observe only the staged-copy events of
 * roles that its windows reuse: bit0 decode, bit1 prompt. ready=0 changes no
 * batch/State and never waits for the whole forward. The caller retains its
 * windows and retries after its reactive wake/poll. */
lie_status lie_cuda_qwen_collective_stage_ready(lie_cuda_qwen_collective *,uint32_t roles,uint32_t *ready,lie_error *);
/* READY logits use original absolute sampling positions, independent of
 * output ordinals. role0 is each DECODE row; role1 is each selected PREFILL
 * ending. Refusal preserves *position; no model mutation or device copy. */
lie_status lie_cuda_qwen_collective_logit_position(lie_cuda_qwen_collective *,uint32_t role,uint32_t row,uint64_t *position,lie_error *);
typedef struct {uint32_t slot,role,row;int32_t token;uint64_t position;} lie_cuda_qwen_collective_sample;
/* Startup IDLE before any request/round. Copies physical-slot sampling and
 * admits the shared original GPU producer, including every reachable row/SDK
 * shape. Re-captures initial memory room after these resources are allocated.
 * No numerical payload is executed. Sampling reconfiguration is separate. */
lie_status lie_cuda_qwen_collective_sample_prepare(lie_cuda_qwen_collective *,const lie_draft_sampling *,uint32_t,lie_error *);
lie_status lie_cuda_qwen_collective_sample_resources(lie_cuda_qwen_collective *,lie_cuda_sampling_streams_sizes *,lie_error *);
/* Between retired rounds. Copies per-physical-slot profiles; changing a
 * FILLING/LIVE slot's profile is refused so active Stream sampling remains
 * immutable. Unchanged profiles are a no-op. Changed profiles re-admit only
 * private main/initial/grouped/mapped sampling producers, with exact reachable
 * SDK shapes/budgets; weights, State, buffers, pending rows, queue/completion
 * and the original cache gate are retained. No numerical forward/readback.
 * Previous sample/verification/draft result loans expire. Partial resource
 * replacement poisons a closable owner; it never publishes mixed profiles.
 * Configuration admission occurs outside numerical inference. The retained
 * producers create no stream/event/worker. */
lie_status lie_cuda_qwen_collective_sampling_configure(lie_cuda_qwen_collective *,const lie_draft_sampling *,uint32_t,lie_error *);
/* READY -> SAMPLING -> SAMPLED: original decode sample_streams over real
 * collective BF16 logits, original stream order and absolute positions.
 * Continue step/fd observation; no new worker/event or hot allocation. Picks
 * are staged metadata, not accepted State/output. Empty decode is SAMPLED. */
lie_status lie_cuda_qwen_collective_sample_begin(lie_cuda_qwen_collective *,lie_error *);
/* After checked commit, before next begin: sample prompt endings individually
 * in original _joined order, using sample_rows's values-before-IDs rule.
 * SAMPLING returns to IDLE; step/fd drive the same borrowed completion. */
lie_status lie_cuda_qwen_collective_sample_join_begin(lie_cuda_qwen_collective *,lie_error *);
/* SAMPLED or checked committed IDLE. Owned picks expire at next begin/reset/
 * make_room/close. Decode picks precede joined prompt picks; no emission. */
lie_status lie_cuda_qwen_collective_sample_get(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_sample **,uint32_t *,lie_error *);
/* Borrowed Linux poll/epoll FD aggregating the numerical/sampling and GDN
 * acceptance completion notices/watchdogs. Never read or close it directly. */
int lie_cuda_qwen_collective_fd(const lie_cuda_qwen_collective *);
/* Accepts the complete windows (AR); numerical prefixes for speculative MTP
 * are intentionally outside this entry. Commit is asynchronous. A GDN round
 * can return in IDLE after its ordered commit is queued while its old GPU
 * result/tables remain owned. step (including in IDLE), later owner calls and
 * checked close retire that result; a successor uses the other cycle on the
 * same queue. Failure poisons, never rolls back State. */
lie_status lie_cuda_qwen_collective_accept(lie_cuda_qwen_collective *,lie_error *);
typedef struct {
    uint32_t slot,rows,remaining_outputs,eos_count;
    const int32_t *sampled,*eos;
} lie_cuda_qwen_collective_verification;
typedef struct {
    uint32_t slot,window_rows,kept,accepted_drafts;
    const int32_t *tokens; /* Original path[1:] operands followed by terminal. */
} lie_cuda_qwen_collective_verified;
/* READY only, in the actual DECODE segment order, every segment once.
 * Original streams.accept over chain parents, then gdn_multi.keep and
 * commit(states=False): only the verified prefix advances GDN, PLE and pos.
 * Main sampled rows must already come from completed original GPU sampling;
 * this metadata entry does not produce them or qualify stochastic sampling.
 * Positive remaining_outputs is required for an admitted live request.
 * All input validation precedes submission. Tokens/EOS may be released after
 * return. Uses the existing asynchronous COMMIT frontier, no new event/wait.
 * Prompt pieces retain complete acceptance. No stream emit/grammar mutation
 * or new-output-dependent request termination is performed by this entry. */
lie_status lie_cuda_qwen_collective_verify(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_verification *,uint32_t,lie_error *);
/* SAMPLED only: bind each request's original producer-owned completed sampled
 * rows to verification. Caller supplies slot/rows/remaining/EOS in decode
 * segment order and leaves sampled=NULL. Original keep/partial State commit
 * then uses the existing COMMIT frontier. No unretired result may enter it. */
lie_status lie_cuda_qwen_collective_verify_sampled(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_verification *,uint32_t,lie_error *);
/* IDLE after checked verification commit. Owned immutable metadata, in decode
 * segment order; output count equals kept. Refusal preserves both outputs.
 * Loans expire at next main begin, reset, make_room or close. These tokens
 * are verified but are not yet delivered by a request/output controller. */
lie_status lie_cuda_qwen_collective_verified_get(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_verified **,uint32_t *,lie_error *);
lie_status lie_cuda_qwen_collective_reset(lie_cuda_qwen_collective *,uint32_t slot,lie_error *);
/* IDLE request retirement plus original drop_kept/shrink: discard all prefix
 * entries of this State, reset accepted/draft/window metadata, shrink to FIRST
 * and return the State to the original free stack. Shared by warm/drop clients.
 * Failure retains closable ownership; reset's ordinary kept-State finish
 * behavior remains unchanged. */
lie_status lie_cuda_qwen_collective_forget(lie_cuda_qwen_collective *,uint32_t,lie_error *);
/* Stops future submission; close performs actual retirement. Cancellation of
 * this mutable original flow abandons all contexts owned by the cohort. */
lie_status lie_cuda_qwen_collective_cancel(lie_cuda_qwen_collective *,lie_error *);
/* Idle or failed only. A failed owner drains before retiring I/O/DEVICE loans;
 * failed retirement retains the handle. External weights/pipeline/memory live
 * until checked close succeeds. No foreign stream or process is affected. */
lie_status lie_cuda_qwen_collective_close(lie_cuda_qwen_collective **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
