/* SPDX-License-Identifier: MIT */
/* Experimental transitional execution ABI; linking is opt-in, qualification separate.
 * Not an autonomous LIE backend or its eventual numerical/device ABI.
 * Evolve behind LIE-owned contracts: see docs/BACKEND.md and docs/reference/ABI.md. */
#ifndef LIE_EXECUTOR_H
#define LIE_EXECUTOR_H
#include "lie/status.h"
#include "lie/penalties.h"
#include "lie/reasoning_format.h"
#include <stddef.h>
#include <stdint.h>
#include "lie/rope.h"
#include "lie/dispatch.h"
#include "lie/kernel_plan.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_EXECUTOR_ABI 7u
typedef struct lie_model lie_model;
typedef struct lie_sequence lie_sequence;
typedef struct {
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t context_tokens;
    uint32_t prefill_chunk_tokens;
    lie_rope_profile rope_profile;
} lie_model_options;
typedef struct {
    uint32_t abi_version, context_tokens, vocab_tokens, prefill_capacity;
    uint32_t native_batch_capacity; /* Exposed adapter capacity, not a GPU claim. */
    uint32_t speculative_supported;
    uint64_t weights_bytes, session_bytes, deferred_workspace_bytes;
} lie_model_info;
typedef struct { int32_t token; uint32_t emitted, stop, position; } lie_decode_result;
/* Additive owner-only observation. The selected terminal ID is excluded from
 * emitted output/usage. Unknown is -1, never inferred from the last output ID.
 * Unsupported providers return LIE_UNSUPPORTED without modifying *token. */
lie_status lie_sequence_terminal_token(lie_sequence *, int32_t *token, lie_error *);
/* Reopen the committed numerical frontier after an observed, uncommitted stop.
 * The owner must supply its exact position. Preserve physical tokens, KV,
 * sampler history and RNG. Unsupported providers leave the sequence stopped. */
lie_status lie_sequence_resume_after_terminal(lie_sequence *, uint32_t position, lie_error *);
/* EOS remains a sampled token in fixed-budget measurements; it is not masked.
 * The default stops at EOS. Select before prefill/restore/sampling, on the owner. */
typedef enum { LIE_EOS_STOP = 0, LIE_EOS_IGNORE = 1 } lie_eos_policy;
lie_status lie_sequence_set_eos_policy(lie_sequence *, lie_eos_policy, lie_error *);
typedef enum { LIE_CHAT_SYSTEM, LIE_CHAT_USER, LIE_CHAT_ASSISTANT, LIE_CHAT_TOOL } lie_chat_role;
typedef struct { lie_chat_role role; const char *content; size_t bytes; } lie_chat_message;
#define LIE_CHAT_BODY_BYTES (8u * 1024u * 1024u)
#define LIE_CHAT_MAX_MESSAGES 1024u
#define LIE_CHAT_MAX_TOOLS 128u
#define LIE_CHAT_MAX_CALLS 16u
#define LIE_CHAT_MAX_ARGUMENTS 128u
/* ABI 6: nonzero lengths are exact borrowed spans, including decoded NUL;
 * zero retains bounded C-string input for existing callers. Non-string values
 * contain complete encoded JSON. Rebuild all providers and callers together. */
typedef struct {
    const char *name, *value;
    uint32_t is_string;
    size_t name_bytes, value_bytes;
} lie_tool_argument;
typedef struct {
    const char *id, *name;
    const lie_tool_argument *arguments;
    size_t argument_count;
} lie_tool_call;
typedef enum {
  LIE_THINKING_DEFAULT,
  LIE_THINKING_OFF,
  LIE_THINKING_ON
} lie_thinking_mode;
typedef enum {
  LIE_REASONING_DEFAULT,
  LIE_REASONING_MINIMAL,
  LIE_REASONING_LOW,
  LIE_REASONING_MEDIUM,
  LIE_REASONING_HIGH,
  LIE_REASONING_XHIGH
} lie_reasoning_effort;
typedef struct {
  lie_thinking_mode mode;
  lie_reasoning_effort effort;
  uint32_t discard_history; /* Zero preserves assistant reasoning. */
  uint32_t budget_tokens; /* Includes closing tokens; zero disables the cap. */
  uint32_t budget_set; /* Request override; zero inherits the core policy. */
} lie_reasoning_options;
/* Additive owner-only metadata, no numerical work. Caller initializes the
 * tagged destination. Success copies a valid immutable model format; an
 * unsupported provider leaves it unchanged and the core refuses thinking
 * requests. Ordinary text/token requests remain available. */
lie_status lie_model_get_reasoning_format(lie_model *, lie_reasoning_format *,
                                           lie_error *);
/* Complete model-declared close sequence, including any answer separator
 * after the close marker; never guessed by the scheduler. Read-only on the
 * device owner; unsupported models must refuse. No numerical forward. Once
 * forcing starts, every ID is accepted through decode, subject to ordinary
 * cancellation, stop and total-output limits. */
#define LIE_REASONING_CLOSE_MAX 32u
lie_status lie_model_reasoning_close_tokens(lie_model *, int32_t *, size_t,
                                             size_t *, lie_error *);
/* Override the next accepted token on the existing decode path. The next call
 * must have a one-token budget. Grammar, history and numerical state advance
 * normally; output/usage are published only after completed inference. */
lie_status lie_sequence_force_next_token(lie_sequence *, int32_t, lie_error *);
typedef struct {
    const char *tool_call_id, *name;
    const lie_tool_call *calls;
    size_t call_count;
    const char *reasoning_content; /* Assistant only; copied on admission. */
} lie_chat_details;
typedef struct {
    const char *name, *description, *parameters_json, *definition_json;
} lie_chat_tool;
typedef struct {
    const lie_chat_message *messages;
    const lie_chat_details *details; /* Optional for ordinary text-only history. */
    size_t count;
    const lie_chat_tool *tools;
    size_t tool_count;
    uint32_t require_tool_call;
    lie_reasoning_options reasoning;
} lie_chat_template;
/* Additive generation controls; default initialization is greedy. The caller
 * supplies ABI/version size; configuration occurs before any prefill/dispatch. */
#define LIE_GENERATION_ABI 4u
#define LIE_LOGIT_BIAS_MAX 1024u
#define LIE_TOP_LOGPROBS_MAX 20u
typedef struct {
  int32_t token;
  double bias;
} lie_logit_bias;
typedef enum {
  LIE_FORMAT_TEXT,
  LIE_FORMAT_JSON_OBJECT,
  LIE_FORMAT_JSON_SCHEMA
} lie_output_format;
typedef struct {
  uint32_t abi_version, struct_bytes;
  double temperature, top_p, frequency_penalty, presence_penalty;
  int64_t
      seed; /* -1 = provider entropy; nonnegative = reproducible draw seed. */
  const lie_logit_bias *logit_bias;
  size_t logit_bias_count;
  uint32_t logprobs, top_logprobs;
  int32_t top_k; /* Zero disables; a positive value caps candidate count. */
  double min_p; /* 0..1; relative to the most probable retained candidate. */
  lie_penalty_options penalties;
} lie_generation_options;
lie_status lie_sequence_configure(lie_sequence *,
                                  const lie_generation_options *, lie_error *);
/* Model-neutral constrained sampling, compiled before prefill. Accepted target
 * tokens obey the grammar, including speculative verification. Provider types
 * and vocabulary tries remain inside the explicitly selected provider. */
typedef struct {
  lie_output_format format;
  const char *schema_json;
  uint32_t strict;
  const lie_chat_tool *tools;
  size_t tool_count;
  uint32_t required, parallel;
  uint32_t
      thinking; /* Answer grammar follows the model reasoning close marker. */
  const char *required_answer_close; /* Model marker for a thinking-chat answer policy.
      TEXT requires visible text. JSON_OBJECT permits prose around the first object.
      Borrowed only during compilation. NULL retains the request format semantics. */
} lie_generation_constraints;
lie_status lie_sequence_constrain(lie_sequence *,
                                  const lie_generation_constraints *,
                                  lie_error *);
/* Additive provider opt-in for automatic optional/non-strict tool syntax.
 * Zero preserves legacy optional behavior on an unbound provider; strict,
 * required and explicit structured-output requests never silently fall back.
 * Owner calls only, model remains alive. Default implementation returns zero. */
uint32_t lie_model_tool_syntax_supported(lie_model *);
typedef struct {
  int32_t token;
  double logprob;
  char text[256];
  size_t bytes;
} lie_token_probability;
typedef struct {
  lie_token_probability token;
  lie_token_probability top[LIE_TOP_LOGPROBS_MAX];
  uint32_t top_count;
  uint32_t
      reasoning; /* Token selected while the model reasoning frame was open. */
} lie_token_logprobs;
/* Link-time selected provider, never an automatic failure fallback. */
const char *lie_backend_name(void);
const char *lie_backend_ownership(void);
/* Additive diagnostic; dense selection ownership, not complete executor ownership. */
const char *lie_backend_dense_sampling(void);
const char *lie_backend_source_pin(void);
int lie_backend_is_synthetic(void);
/* Selected composition binding; the scheduler does not select/fallback engines. */
lie_status lie_backend_open(const char *, const lie_model_options *, lie_model **, lie_error *);
/* Additive explicit capacity at model admission. Existing open retains width 1. */
#define LIE_DECODE_MAX_ROWS 8u
lie_status lie_backend_open_batch(const char *, const lie_model_options *, uint32_t,
                                  lie_model **, lie_error *);
/* Experimental blocking ABI. All operations except cancel must be called by
 * the same device worker that opened the model. No independent scheduler in
 * the adapter. C pointers/lengths are borrowed for the duration of the call.
 * Success means completion, not enqueue. FAILED poisons the model instance;
 * it must not be retried or treated as a cache miss. No CPU-forward fallback.
 * No handle can be freed while another thread can still cancel/use it. */
lie_status lie_gufo_open(const char *path, const lie_model_options *, lie_model **out, lie_error *);
lie_status lie_model_get_info(lie_model *, lie_model_info *, lie_error *);
/* Additive owner-only diagnostics. No device call/wait, including after poison.
 * Tagged output required; unsupported providers return a supported=false view.
 * Observations count only actual prefill attention selections. */
lie_status lie_model_attention_dispatch_snapshot(lie_model *,
  lie_attention_dispatch_info *, lie_error *);
/* Owner-only, static admission selection. No device call or synchronization;
 * providers without a typed plan return supported=false. */
lie_status lie_model_kernel_plan_snapshot(lie_model *,lie_kernel_plan_info *,lie_error *);
/* Owner-only close: success must clear the handle. Failure may either clear
 * an already released handle or retain it for owner-side release retry. A
 * retained handle is closing, never reusable for inference. */
lie_status lie_model_close(lie_model **, lie_error *);
lie_status lie_model_tokenize(lie_model *, const char *utf8, size_t bytes,
                              int32_t *out, size_t capacity, size_t *required, lie_error *);
/* Literal bytes, with vocabulary-control matching disabled and no BOS/EOS.
 * Used only to reconstruct a partial ordinary token at a cache byte frontier;
 * complete canonical suffix IDs are copied without retokenization. */
lie_status lie_model_tokenize_literal(lie_model *, const char *, size_t,
    int32_t *, size_t, size_t *, lie_error *);
lie_status lie_model_token_text(lie_model *, int32_t token, char *out, size_t capacity,
                                size_t *required, lie_error *);
/* Owner-only vocabulary metadata; no model forward or sampler mutation.
 * Success copies exactly 0 or 1. Invalid tokens/destinations refuse. */
lie_status lie_model_token_is_stop(lie_model *, int32_t token, uint32_t *out, lie_error *);
/* All tokenizer control/special IDs, including non-stop framing tokens.
 * Exactly 0 or 1 on success, same owner/lifetime rules as is_stop. Unsupported
 * metadata refuses textual cache rebasing, never guesses from token spelling. */
lie_status lie_model_token_is_control(lie_model *, int32_t, uint32_t *, lie_error *);
/* Bounded text-only Qwen rendering; caller owns token buffer.
 * BUFFER_SMALL reports required physical tokens without creating/mutating a
 * session. */
lie_status lie_model_chat_tokens(lie_model *, const lie_chat_message *, size_t count,
                                 int32_t *out, size_t capacity, size_t *required, lie_error *);
lie_status lie_model_chat_tokens_ex(lie_model *, const lie_chat_template *,
                                    int32_t *out, size_t capacity, size_t *required, lie_error *);
/* Model-template boundary before the last user message preceding the first
 * assistant. No state/GPU work; zero means no stable chat anchor. */
lie_status lie_model_chat_anchor(lie_model *,const int32_t *,size_t,size_t *,lie_error *);
lie_status lie_sequence_create(lie_model *, lie_sequence **out, lie_error *);
/* Same close/retained-handle rules as lie_model_close; retire every retained
 * sequence before releasing its model. */
lie_status lie_sequence_close(lie_sequence **, lie_error *);
/* Append-only cumulative physical token prefix. Delta <= configured chunk.
 * Prefix mismatch/refusal occurs before GPU submission; no arbitrary truncate. */
lie_status lie_sequence_prefill(lie_sequence *, const int32_t *prefix, size_t tokens, lie_error *);
/* AR only, one confirmed token maximum. Sampling state is per sequence. */
lie_status lie_sequence_decode(lie_sequence *, lie_decode_result *, lie_error *);
typedef struct { lie_status status; lie_decode_result result; } lie_decode_outcome;
/* Completed independent rows, same model/owner, unique handles, 1..admitted width.
 * Cancelled rows have no publishable output. Any non-cancellation execution
 * failure poisons the shared model and invalidates every output from this call.
 * LIE never retries a failed batch. Upstream may internally recover an untouched
 * row; this remains delegated behavior, not a LIE scheduling retry. */
lie_status lie_sequences_decode(lie_sequence *const *, size_t,
                                lie_decode_outcome *, lie_error *);
lie_status lie_sequence_logits(lie_sequence *, float *out, size_t capacity, size_t *required, lie_error *);
/* Target logits after grammar/bias/penalties and temperature, before filters. */
lie_status lie_sequence_sampling_logits(lie_sequence *, float *, size_t, size_t *, lie_error *);
/* Thread-safe latch only; no GPU preemption. In-flight work completes; its
 * output is suppressed on cancellation. Lifetime must be pinned externally. */
void lie_sequence_cancel(lie_sequence *);
#ifdef __cplusplus
}
#endif
#endif
