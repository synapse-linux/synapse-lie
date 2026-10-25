/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_CONTEXT_H
#define LIE_AGENT_CONTEXT_H
#include "run.h"
#define LA_CONTEXT_VERSION 1u
#define LA_INSTRUCTION_FILE_BYTES 32768u
#define LA_INSTRUCTION_TOTAL_BYTES (256u * 1024u)
#define LA_INSTRUCTION_FILES 64u
#define LA_DEFAULT_CONTEXT_TOKENS 8192u
#define LA_DEFAULT_RUN_TOKEN_BUDGET 262144u

/* Project text supplies scoped guidance, never execution authorization. The
 * snapshot preserves source bytes/hashes before generation-request admission. */
json_object *la_context_instructions(la_store *, const la_run_options *, la_error *);
/* 0 unchanged, 1 a prepared call needs model review, 2 invalid tool path,
 * -1 cannot establish current instructions. For 0/1, *hash is the current
 * fingerprint copied into the caller's 65-byte buffer. */
int la_context_guard(la_store *, const la_run_options *, json_object *intent,
                      char hash[65], la_error *);
/* Prepend current project guidance to the durable conversational projection. */
json_object *la_context_messages(json_object *history, json_object *instructions, la_error *);
/* Approximation only; numerical/context admission still belongs to the backend.
 * Includes request bytes, framing allowance and output reservation. */
json_object *la_context_budget(json_object *request, const la_run_options *,
                                uint64_t reserved_before, la_error *);
unsigned la_context_limit(const la_run_options *);
uint64_t la_context_run_budget(const la_run_options *);
#endif
