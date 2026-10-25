/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_ARTIFACT_H
#define LIE_AGENT_ARTIFACT_H
#include "store.h"
#include "process.h"
#define LA_ARTIFACT_INLINE_BYTES 8192u
#define LA_ARTIFACT_MAX_BYTES (8u * 1024u * 1024u)
#define LA_ARTIFACT_PAGE_BYTES 4096u
#define LA_ARTIFACT_SESSION_BYTES UINT64_C(1073741824)
#define LA_ARTIFACT_SESSION_FILES 8192u
/* Session blob headroom only. Workspace-wide journal/disk reservation is a
 * separate release contract; this does not reserve OS filesystem blocks. */
int la_artifact_admit(la_store *, la_error *);
int la_artifact_usage(la_store *, uint64_t *bytes, unsigned *files, la_error *);
int la_artifact_validate(json_object *descriptor, la_error *);
/* Durable no-replace blob before journal registration. Small results retain
 * their original shape. Large results return a bounded reference/preview. */
json_object *la_artifact_externalize(la_store *, json_object *result,
                                     json_object **descriptor, la_error *);
/* Called inside the effect-result transaction; references are never committed
 * independently of the effect result and correlated tool message. */
int la_artifact_register(la_store *, const char *operation, json_object *descriptor, la_error *);
int la_artifact_verify_all(la_store *, la_tick, void *, la_error *);
json_object *la_artifact_read(la_store *, const char *sha256, uint64_t offset,
                              unsigned limit, la_tick, void *, la_error *);
json_object *la_artifact_list(la_store *, la_error *);
json_object *la_artifact_inventory(la_store *, bool include_unregistered, la_error *);
/* Explicit operator inspection can read a verified published-but-unregistered
 * object after a failed result commit. Model tools never use this exception. */
json_object *la_artifact_inspect(la_store *, const char *sha256, uint64_t offset,
                                 unsigned limit, bool allow_unregistered, la_error *);
/* Exclusive offline writer only, and no pending/uncertain effects. Never
 * removes a registered blob or journal row. */
json_object *la_artifact_prune(la_store *, la_error *);
#endif
