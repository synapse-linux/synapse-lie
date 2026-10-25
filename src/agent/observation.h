/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_OBSERVATION_H
#define LIE_AGENT_OBSERVATION_H
#include "store.h"

#define LA_OBSERVATION_REPLAY_BYTES (8u * 1024u * 1024u)
#define LA_OBSERVATION_RECORDS 4096u
#define LA_OBSERVATION_FRAME_BYTES 65536u
#define LA_OBSERVATION_DATA_BYTES 32768u
#define LA_OBSERVATION_BATCH 32u
typedef struct la_observation la_observation;
/* Independent read-only connection; no job event loan or writer lease. */
la_observation *la_observation_open(la_store *writer, const char *epoch, la_error *);
void la_observation_close(la_observation **);
/* No read transaction survives a call. Uncommitted writer work is invisible.
 * Busy readers defer rather than block the agent; other errors are explicit. */
int la_observation_poll(la_observation *, la_error *);
json_object *la_observation_snapshot(la_observation *, la_error *);
json_object *la_observation_event_range(la_observation *, uint64_t sequence,
                                       unsigned offset, unsigned limit, la_error *);
/* NULL means valid; otherwise a fixed resynchronization/format reason.
 * Cursor text is owner-epoch:durable-sequence, not a command replay token. */
const char *la_observation_cursor(la_observation *, const char *, uint64_t *);
const char *la_observation_next(la_observation *, uint64_t after, size_t *bytes, uint64_t *sequence);
bool la_observation_expired(const la_observation *, uint64_t);
json_object *la_observation_stats(const la_observation *);
const char *la_observation_epoch(const la_observation *);
#endif
