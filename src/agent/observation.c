/* SPDX-License-Identifier: MIT */
#include "observation.h"
#include "lie/text.h"
#include <errno.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SEQUENCE_MAX UINT64_C(9007199254740991)
typedef struct { uint64_t sequence; char *wire; size_t bytes; } record;
struct la_observation {
  la_store reader;
  la_store *writer;
  char epoch[LA_ID_BYTES];
  record records[LA_OBSERVATION_RECORDS];
  size_t head, count, bytes;
  uint64_t floor, pulled, committed, evictions, skips;
  sqlite3_int64 changes;
  json_object *connection; /* Fixed, credential-free configuration for this owner epoch. */
};
static bool identifier(const unsigned char *s, int bytes, size_t maximum) {
  if (!s || bytes < 1 || (size_t)bytes > maximum || memchr(s, 0, (size_t)bytes) ||
      !lie_utf8_valid((const char *)s, (size_t)bytes, false)) return false;
  for (int i = 0; i < bytes; ++i) if (s[i] < 32 || s[i] == 127) return false;
  return true;
}
static sqlite3_stmt *prepare(la_observation *o, const char *sql) {
  sqlite3_stmt *q = NULL;
  if (sqlite3_prepare_v2(o->reader.db, sql, -1, &q, NULL) != SQLITE_OK) return NULL;
  return q;
}
static int frontier(la_observation *o, uint64_t *out) {
  sqlite3_stmt *q = prepare(o, "SELECT COALESCE(MAX(seq),0) FROM events");
  if (!q) return -1;
  int rc = sqlite3_step(q);
  sqlite3_int64 seq = rc == SQLITE_ROW ? sqlite3_column_int64(q, 0) : -1;
  sqlite3_finalize(q);
  if (seq < 0 || (uint64_t)seq > SEQUENCE_MAX) return -1;
  *out = (uint64_t)seq; return 0;
}
static void evict(la_observation *o) {
  record *r = &o->records[o->head];
  o->floor = r->sequence; o->bytes -= r->bytes;
  free(r->wire); *r = (record){0};
  o->head = (o->head + 1) % LA_OBSERVATION_RECORDS; --o->count; ++o->evictions;
}
static json_object *envelope(la_observation *o, uint64_t seq) {
  json_object *v = json_object_new_object();
  json_object_object_add(v, "schema", json_object_new_int(1));
  json_object_object_add(v, "source", json_object_new_string("lie-agent"));
  json_object_object_add(v, "scope", json_object_new_string("session"));
  json_object_object_add(v, "epoch", json_object_new_string(o->epoch));
  json_object_object_add(v, "session", json_object_new_string(o->reader.id));
  json_object_object_add(v, "sequence", json_object_new_uint64(seq));
  char cursor[64]; snprintf(cursor, sizeof(cursor), "%s:%llu", o->epoch, (unsigned long long)seq);
  json_object_object_add(v, "cursor", json_object_new_string(cursor));
  return v;
}
static char *project(la_observation *o, sqlite3_stmt *q, size_t *bytes) {
  uint64_t seq = (uint64_t)sqlite3_column_int64(q, 0);
  const unsigned char *kind = sqlite3_column_text(q, 2), *run = sqlite3_column_text(q, 3);
  json_object *v = envelope(o, seq), *data = NULL;
  bool kind_ok = identifier(kind, sqlite3_column_bytes(q, 2), 64);
  bool run_ok = identifier(run, sqlite3_column_bytes(q, 3), 32) && la_valid_id((const char *)run);
  json_object_object_add(v, "at_ms", json_object_new_int64(sqlite3_column_int64(q, 1)));
  json_object_object_add(v, "type", json_object_new_string(kind_ok ? (const char *)kind : "journal.invalid"));
  json_object_object_add(v, "run", run_ok ? json_object_new_string((const char *)run) : NULL);
  sqlite3_int64 size = sqlite3_column_int64(q, 4);
  const char *text = (const char *)sqlite3_column_text(q, 5);
  if (text && sqlite3_column_bytes(q, 5) <= (int)LA_OBSERVATION_DATA_BYTES) {
    la_error ignored = {{0}}; data = la_json(text, (size_t)sqlite3_column_bytes(q, 5), &ignored);
  }
  const char *operation = la_string(data, "operation");
  json_object_object_add(v, "operation", la_valid_id(operation) ? json_object_new_string(operation) : NULL);
  json_object_object_add(v, "data_bytes", json_object_new_int64(size));
  json_object_object_add(v, "data_omitted", json_object_new_boolean(!data));
  json_object_object_add(v, "data", data);
  if (!data) {
    json_object_object_add(v, "retrieval", json_object_new_string("event_range"));
    json_object_object_add(v, "omission_reason", json_object_new_string(
        size > LA_OBSERVATION_DATA_BYTES ? "projection_limit" : "invalid_journal_data"));
  }
  size_t n; const char *json = json_object_to_json_string_length(v, JSON_C_TO_STRING_PLAIN, &n);
  char *wire = n + 128 <= LA_OBSERVATION_FRAME_BYTES ? malloc(n + 128) : NULL;
  if (wire) {
    int written = snprintf(wire, n + 128, "id: %s:%llu\nevent: agent.event\ndata: %s\n\n",
                           o->epoch, (unsigned long long)seq, json);
    if (written < 0 || (size_t)written >= n + 128) { free(wire); wire = NULL; }
    else *bytes = (size_t)written;
  }
  json_object_put(v); return wire;
}
la_observation *la_observation_open(la_store *writer, const char *epoch, la_error *e) {
  if (!writer || !writer->db || !la_valid_id(epoch)) { la_fail(e, "Invalid observer journal owner"); return NULL; }
  la_observation *o = calloc(1, sizeof(*o));
  if (!o) { la_fail(e, "Cannot allocate observer replay"); return NULL; }
  o->reader.lock_fd = -1; o->writer = writer; o->changes = -1; strcpy(o->epoch, epoch);
  la_error ignored = {{0}};
  json_object *config = la_store_metadata_get(writer, "config", &ignored);
  const char *backend = la_string(config, "backend"), *model = la_string(config, "model");
  if (backend && (!strcmp(backend, "http") || !strcmp(backend, "native")) &&
      model && strlen(model) <= 256) {
    o->connection = json_object_new_object();
    json_object_object_add(o->connection, "configured_backend", json_object_new_string(backend));
    json_object_object_add(o->connection, "configured_model", json_object_new_string(model));
    json_object_object_add(o->connection, "identity_verified", json_object_new_boolean(false));
  }
  json_object_put(config);
  if (la_store_readonly(&o->reader, writer->root, writer->id, e)) goto fail;
  sqlite3_busy_timeout(o->reader.db, 0);
  if (sqlite3_exec(o->reader.db, "PRAGMA query_only=ON;PRAGMA trusted_schema=OFF;PRAGMA cache_size=-256;PRAGMA mmap_size=0;",
                   NULL, NULL, NULL) != SQLITE_OK || frontier(o, &o->pulled)) {
    la_fail(e, "Cannot initialize observer journal frontier"); goto fail;
  }
  o->floor = o->committed = o->pulled; return o;
fail:
  la_observation_close(&o); return NULL;
}
void la_observation_close(la_observation **out) {
  if (!out || !*out) return;
  la_observation *o = *out; *out = NULL;
  while (o->count) evict(o);
  json_object_put(o->connection);
  la_store_close(&o->reader); free(o);
}
int la_observation_poll(la_observation *o, la_error *e) {
  if (!o) return 0;
  if (!sqlite3_get_autocommit(o->writer->db)) return 0;
  sqlite3_int64 changed = sqlite3_total_changes64(o->writer->db);
  if (changed == o->changes) return 0;
  sqlite3_stmt *q = NULL;
  if (sqlite3_exec(o->reader.db, "BEGIN", NULL, NULL, NULL) != SQLITE_OK) return 0;
  uint64_t high;
  if (frontier(o, &high)) goto failed;
  if (high < o->pulled) goto failed;
  o->committed = high;
  if (high - o->pulled > LA_OBSERVATION_RECORDS) {
    while (o->count) evict(o);
    o->floor = o->pulled = high - LA_OBSERVATION_RECORDS; ++o->skips;
  }
  q = prepare(o, "SELECT seq,at_ms,kind,run,length(CAST(data AS BLOB)),"
                "CASE WHEN length(CAST(data AS BLOB))<=32768 THEN data END "
                "FROM events WHERE seq>? AND seq<=? ORDER BY seq LIMIT 32");
  if (!q) goto failed;
  sqlite3_bind_int64(q, 1, (sqlite3_int64)o->pulled);
  sqlite3_bind_int64(q, 2, (sqlite3_int64)high);
  int rc;
  while ((rc = sqlite3_step(q)) == SQLITE_ROW) {
    uint64_t seq = (uint64_t)sqlite3_column_int64(q, 0); size_t bytes = 0;
    if (seq <= o->pulled || seq > high) goto failed;
    char *wire = project(o, q, &bytes);
    if (!wire) goto failed;
    while (o->count && (o->count == LA_OBSERVATION_RECORDS ||
           bytes > LA_OBSERVATION_REPLAY_BYTES - o->bytes)) evict(o);
    size_t slot = (o->head + o->count) % LA_OBSERVATION_RECORDS;
    o->records[slot] = (record){seq, wire, bytes}; ++o->count; o->bytes += bytes; o->pulled = seq;
  }
  sqlite3_finalize(q); q = NULL;
  if (rc != SQLITE_DONE || sqlite3_exec(o->reader.db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) goto failed;
  if (o->pulled == high) o->changes = changed;
  return 0;
failed: {
  int failure = sqlite3_errcode(o->reader.db);
  sqlite3_finalize(q);
  sqlite3_exec(o->reader.db, "ROLLBACK", NULL, NULL, NULL);
  if (failure == SQLITE_BUSY || failure == SQLITE_LOCKED) return 0;
  la_fail(e, "Observer journal projection is unavailable"); return -1;
}
}
json_object *la_observation_snapshot(la_observation *o, la_error *e) {
  if (!o || sqlite3_exec(o->reader.db, "BEGIN", NULL, NULL, NULL) != SQLITE_OK) goto failed;
  uint64_t high; sqlite3_stmt *q = NULL; json_object *state = NULL;
  if (frontier(o, &high)) goto rollback;
  q = prepare(o, "SELECT CASE WHEN length(CAST(value AS BLOB))<=4096 THEN value END FROM metadata WHERE key='snapshot'");
  if (!q || sqlite3_step(q) != SQLITE_ROW) goto rollback;
  const char *raw = (const char *)sqlite3_column_text(q, 0);
  if (raw) state = la_json(raw, (size_t)sqlite3_column_bytes(q, 0), e);
  sqlite3_finalize(q); q = NULL;
  if (!state || !la_string(state, "nonce") || strcmp(la_string(state, "nonce"), o->epoch) ||
      !la_string(state, "state") || sqlite3_exec(o->reader.db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) goto rollback;
  if (high > o->committed) o->committed = high;
  json_object *v = envelope(o, high);
  json_object_object_add(v, "type", json_object_new_string("session.snapshot"));
  json_object_object_add(v, "projection", json_object_new_string("session_state"));
  json_object_object_add(v, "state", state);
  json_object_object_add(v, "connection", json_object_get(o->connection));
  json_object_object_add(v, "event_range_path", json_object_new_string("/v1/session/event/"));
  return v;
rollback:
  sqlite3_finalize(q); json_object_put(state);
  sqlite3_exec(o->reader.db, "ROLLBACK", NULL, NULL, NULL);
failed:
  la_fail(e, "Observer snapshot is unavailable"); return NULL;
}
json_object *la_observation_event_range(la_observation *o, uint64_t seq,
                                       unsigned offset, unsigned limit, la_error *e) {
  if (!o || !seq || seq > SEQUENCE_MAX || offset > LA_MESSAGE_LIMIT || !limit || limit > 4096) goto invalid;
  sqlite3_stmt *q = prepare(o, "SELECT at_ms,kind,run,length(CAST(data AS BLOB)),"
                            "substr(CAST(data AS BLOB),?,?) FROM events WHERE seq=?");
  if (!q) goto invalid;
  sqlite3_bind_int64(q, 1, (sqlite3_int64)offset + 1); sqlite3_bind_int(q, 2, (int)limit);
  sqlite3_bind_int64(q, 3, (sqlite3_int64)seq);
  int rc = sqlite3_step(q);
  if (rc != SQLITE_ROW) { sqlite3_finalize(q); la_fail(e, rc == SQLITE_DONE ? "event_not_found" : "event_unavailable"); return NULL; }
  sqlite3_int64 total = sqlite3_column_int64(q, 3);
  int bytes = sqlite3_column_bytes(q, 4);
  if (total < 0 || total > LA_MESSAGE_LIMIT || offset > (uint64_t)total || bytes < 0 || bytes > (int)limit) {
    sqlite3_finalize(q); goto invalid;
  }
  unsigned char encoded[5465];
  int n = EVP_EncodeBlock(encoded, bytes ? sqlite3_column_blob(q, 4) : (const unsigned char *)"", bytes);
  if (n < 0 || n >= (int)sizeof(encoded)) { sqlite3_finalize(q); goto invalid; }
  json_object *v = envelope(o, seq);
  const unsigned char *kind = sqlite3_column_text(q, 1), *run = sqlite3_column_text(q, 2);
  json_object_object_add(v, "type", json_object_new_string("event.range"));
  json_object_object_add(v, "event_type", json_object_new_string(
      identifier(kind, sqlite3_column_bytes(q, 1), 64) ? (const char *)kind : "journal.invalid"));
  json_object_object_add(v, "run",
      identifier(run, sqlite3_column_bytes(q, 2), 32) && la_valid_id((const char *)run) ?
        json_object_new_string((const char *)run) : NULL);
  json_object_object_add(v, "at_ms", json_object_new_int64(sqlite3_column_int64(q, 0)));
  json_object_object_add(v, "offset", json_object_new_int64(offset));
  json_object_object_add(v, "total_bytes", json_object_new_int64(total));
  json_object_object_add(v, "bytes", json_object_new_int(bytes));
  json_object_object_add(v, "data_base64", json_object_new_string_len((const char *)encoded, n));
  json_object_object_add(v, "next_offset", json_object_new_int64((sqlite3_int64)offset + bytes));
  json_object_object_add(v, "complete", json_object_new_boolean((sqlite3_int64)offset + bytes == total));
  sqlite3_finalize(q); return v;
invalid:
  la_fail(e, "invalid_event_range"); return NULL;
}
bool la_observation_expired(const la_observation *o, uint64_t cursor) { return cursor < o->floor; }
const char *la_observation_epoch(const la_observation *o) { return o->epoch; }
const char *la_observation_cursor(la_observation *o, const char *s, uint64_t *cursor) {
  if (!s || strlen(s) > 49 || strlen(s) < 34 || s[32] != ':' || !cursor) return "invalid_cursor";
  char epoch[33]; memcpy(epoch, s, 32); epoch[32] = 0;
  if (!la_valid_id(epoch)) return "invalid_cursor";
  const char *n = s + 33; size_t length = strlen(n);
  if (!length || length > 16 || strspn(n, "0123456789") != length || (length > 1 && n[0] == '0')) return "invalid_cursor";
  errno = 0; unsigned long long value = strtoull(n, NULL, 10);
  if (errno || value > SEQUENCE_MAX) return "invalid_cursor";
  if (strcmp(epoch, o->epoch)) return "epoch_changed";
  if (value > o->committed) return "future_cursor";
  if (la_observation_expired(o, value)) return "cursor_expired";
  *cursor = value; return NULL;
}
const char *la_observation_next(la_observation *o, uint64_t after, size_t *bytes, uint64_t *seq) {
  for (size_t i = 0; i < o->count; ++i) {
    record *r = &o->records[(o->head + i) % LA_OBSERVATION_RECORDS];
    if (r->sequence > after) { *bytes = r->bytes; *seq = r->sequence; return r->wire; }
  }
  return NULL;
}
json_object *la_observation_stats(const la_observation *o) {
  json_object *v = json_object_new_object();
  json_object_object_add(v, "replay_bytes", json_object_new_uint64(o->bytes));
  json_object_object_add(v, "replay_limit_bytes", json_object_new_int64(LA_OBSERVATION_REPLAY_BYTES));
  json_object_object_add(v, "records", json_object_new_uint64(o->count));
  json_object_object_add(v, "floor", json_object_new_uint64(o->floor));
  json_object_object_add(v, "projected_through", json_object_new_uint64(o->pulled));
  json_object_object_add(v, "committed_through", json_object_new_uint64(o->committed));
  json_object_object_add(v, "evictions", json_object_new_uint64(o->evictions));
  json_object_object_add(v, "backlog_skips", json_object_new_uint64(o->skips));
  return v;
}
