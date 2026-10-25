/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_QUOTA_H
#define LIE_AGENT_QUOTA_H
#include "agent.h"
#include <sqlite3.h>

#define LA_QUOTA_DEFAULT_BYTES UINT64_C(1073741824)
#define LA_QUOTA_MIN_BYTES (UINT64_C(64) * 1024 * 1024)
#define LA_QUOTA_MAX_BYTES (UINT64_C(1024) * 1024 * 1024 * 1024)
#define LA_QUOTA_CONTROL_BYTES (UINT64_C(32) * 1024 * 1024)
#define LA_QUOTA_JOURNAL_FACTOR 4u
#define LA_QUOTA_JOURNAL_CHUNK UINT64_C(131072)
#define LA_QUOTA_BLOB_CHUNK UINT64_C(65536)
#define LA_QUOTA_ROWS 8192u

/* Private admission allocator, separate from attached conversation transactions.
 * Caller holds the session writer, and namespace admission while creating or
 * removing a session. An allocation is charged before raising a database cap
 * or writing a blob. These reservations do not reserve OS filesystem blocks. */
typedef struct {
  sqlite3 *db; /* Borrowed allocator connection; never the session journal. */
  char workspace[LA_ID_BYTES], session[LA_ID_BYTES], nonce[LA_ID_BYTES];
  uint64_t journal_bytes, blob_bytes;
  bool refused;
} la_quota;

int la_quota_open(const char *root, sqlite3 **, la_error *);
int la_quota_workspace(sqlite3 *, const char *workspace, bool configure, uint64_t limit, la_error *);
int la_quota_claim(la_quota *, sqlite3 *, const char *workspace, const char *session,
                     bool create, uint64_t journal_bytes, uint64_t blob_bytes, la_error *);
/* Grow monotonically; failure/rollback never refunds an already committed cap. */
int la_quota_grow(la_quota *, uint64_t journal_bytes, uint64_t blob_bytes, la_error *);
int la_quota_sqlite_limit(la_quota *, sqlite3 *journal, la_error *);
/* Planning headroom; max_page_count remains the actual database-file ceiling. */
int la_quota_sqlite_need(la_quota *, sqlite3 *journal, uint64_t payload_bytes,
                           uint64_t blob_bytes, la_error *);
/* First lower the SQLite cap, then trim the ledger. exact_blob_bytes must be
 * obtained from a bounded no-follow scan while the caller holds the writer. */
int la_quota_reduce(la_quota *, sqlite3 *journal, uint64_t exact_blob_bytes, la_error *);
/* Only after directory/data removal is durable. A stale nonce cannot release
 * a replacement allocation. Repeating an already absent release is harmless. */
int la_quota_release(sqlite3 *, const char *workspace, const char *session, const char *nonce, la_error *);
json_object *la_quota_status(sqlite3 *, const char *workspace, la_error *);
#endif
