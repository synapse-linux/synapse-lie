/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_COMPACT_H
#define LIE_AGENT_COMPACT_H
#include "context.h"
#define LA_SUMMARY_BYTES 32768u
/* The callback returns a retired complete TURN object, never an executable tool.
 * 0 success, 1 failed, 3 budget/pending refusal, 130 cancelled. */
typedef int (*la_compact_generate)(void *, json_object *, json_object **, la_error *);
/* Full journal remains separate. 0 projection returned, 2 projected byte limit,
 * -1 invalid source/projection/storage, 130 cooperative cancellation. */
int la_compact_history(la_store *, la_tick, void *, json_object **, la_error *);
/* Summarize only a prefix ending at a complete tool bundle, keeping two recent
 * bundles. Streams bounded source fragments and commits the final projection
 * atomically; any earlier failure leaves the previous projection in force. */
int la_compact(la_store *, const la_run_options *, const char *run,
                json_object *instructions, la_compact_generate, void *,
                la_tick, void *, json_object **projection, la_error *);
#endif
