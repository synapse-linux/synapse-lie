/* SPDX-License-Identifier: MIT */
#ifndef LIE_FAKE_EXECUTOR_H
#define LIE_FAKE_EXECUTOR_H
#include <stdbool.h>
#include "lie/executor.h"
/* Test process only: deterministic dispatch barriers, never a model. */
typedef enum { FAKE_PREFILL, FAKE_DECODE, FAKE_CAPTURE, FAKE_RESTORE, FAKE_CLOSE, FAKE_STEERING_OPEN, FAKE_STEERING_CHANGE, FAKE_MODEL_CLOSE, FAKE_MTP_SECOND_BURST } fake_phase;
typedef struct { unsigned prefill, decode, text, create, close, batch, capture, restore, model_close; } fake_calls;
void fake_barrier_arm(void); /* Existing decode barrier. */
void fake_barrier_arm_phase(fake_phase);
void fake_barrier_wait(void);
void fake_barrier_release(void);
/* Synthetic one-token first burst; inspect the next actual executor limit.
 * Configure only with no fixture owner running. No numerical MTP is modeled. */
void fake_mtp_short_first_burst(bool);
unsigned fake_mtp_second_burst_limit(void);
/* Reset only with no fixture worker running. */
void fake_calls_reset(void);
void fake_tool_syntax_enable(bool);
/* Set with no fixture owner running; disable artificial decode latency for
 * large token-budget accounting checks. The normal fixture default is 1 ms. */
void fake_decode_delay_ns(unsigned);
void fake_state_fault(unsigned); /* 1 invalid layout, 2 read fault, 3 mutating write fault. */
void fake_close_fault(bool); /* One close fails after retiring its fixture sequence. */
void fake_model_close_fault(bool); /* One model close fails after freeing the fixture. */
/* First N closes retain the handle. Optional broken success exercises the
 * core's close contract check, not a model or device fault. */
void fake_retained_sequence_close(unsigned, bool report_success);
void fake_retained_model_close(unsigned, bool report_success);
void fake_partial_sequence_create(bool);
void fake_configure_fault(bool);
void fake_vision_close_fault(bool); /* One vision close fails after freeing the fixture. */
void fake_sampling_logits_fault(bool); /* One pre-dispatch logits read fails. */
void fake_kernel_plan_fault(unsigned); /* 0 unsupported; 1 fingerprint, 2 read, 3 drift, 4 valid, 5 blank provider, 6 blank entry, 7 missing admitted route, 8 missing observed route. */
void fake_steering_fault(unsigned); /* 1 pure refusal; 2 mutating backend failure. */
void fake_state_padding(unsigned); /* Extra deterministic bytes; set between requests only. */
fake_calls fake_calls_snapshot(void);
lie_generation_options fake_generation_snapshot(void);
typedef struct { unsigned calls, required, parallel; size_t tools; char first_name[129]; } fake_constraints;
fake_constraints fake_constraints_snapshot(void);
void fake_live_sessions(bool); /* Optional synthetic resident capability. */
void fake_chat_anchor(size_t); /* Explicit synthetic anchor position. */
void fake_tokenizer_merge(bool);
void fake_tokenizer_controls(bool);
void fake_tokenizer_fault(bool); /* Synthetic invalid status before token count. */
#endif
