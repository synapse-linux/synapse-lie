/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_STORAGE_H
#define LIE_AGENT_STORAGE_H
#include "store.h"
#include "process.h"
#define LA_STORAGE_INDEX_BYTES (UINT64_C(8) * 1024 * 1024)
#define LA_STORAGE_MODEL_PAYLOAD (UINT64_C(2)*LA_MESSAGE_LIMIT+UINT64_C(65536))
/* Called while namespace admission and (for an existing session) writer are
 * held. A creation is charged and recorded before its first filesystem write. */
int la_storage_bind(la_store *, const char *new_workspace, sqlite3 *creation_index, la_error *);
int la_storage_index_bound(sqlite3 *, bool attached, la_error *);
int la_storage_index_admit(sqlite3 *, la_error *);
int la_storage_trim(la_store *, la_error *);
int la_storage_refresh(la_store *, la_error *);
/* Probe an explicit continuation of waiting_storage. Refusal changes no
 * conversation row and never admits model/tool work. Success reserves once. */
int la_storage_retry_ready(la_store *, la_tick, void *context, la_error *);
json_object *la_storage_budget(la_store *, la_error *);
json_object *la_storage_unpublished(const char *root, sqlite3 *index, const char *workspace, const char *session, la_error *);
int la_storage_forget(const char *root, const char *workspace, const char *session, la_error *);
bool la_storage_recorded(const char *root, const char *session);
json_object *la_storage_view(const char *root, sqlite3 *index, const char *workspace,
                              bool configure, uint64_t limit, bool adopt, la_error *);
#endif
