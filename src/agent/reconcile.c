/* SPDX-License-Identifier: MIT */
#include "reconcile.h"
#include "artifact.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

int la_reconcile_validate(json_object *report, const char *session, la_error *e) {
  size_t bytes = 0;
  const char *wire = report ? json_object_to_json_string_length(report, JSON_C_TO_STRING_PLAIN, &bytes) : NULL;
  json_object *checked = wire && bytes <= LA_RECONCILE_LIMIT ? la_json(wire, bytes, e) : NULL;
  if (!checked || !json_object_is_type(checked, json_type_object)) {
    json_object_put(checked); la_fail(e, "Invalid reconciliation report (maximum 8192 encoded bytes)"); return -1;
  }
  json_object *schema = NULL, *result = NULL, *artifact = NULL;
  json_object_object_get_ex(checked, "schema", &schema);
  bool has_result = json_object_object_get_ex(checked, "result", &result);
  bool has_artifact = json_object_object_get_ex(checked, "artifact", &artifact);
  const char *id = la_string(checked, "session"), *operation = la_string(checked, "operation");
  const char *decision = la_string(checked, "decision"), *note = la_string(checked, "note");
  bool observed = decision && !strcmp(decision, "observed");
  bool allowed = schema && json_object_is_type(schema, json_type_int) && json_object_get_int64(schema) == 1 &&
    la_valid_id(session) && id && !strcmp(id, session) && la_valid_id(operation) && decision &&
    (observed || !strcmp(decision, "not_applied") || !strcmp(decision, "accept_unknown")) &&
    note && *note && strlen(note) <= 2048 && strspn(note, " \t\r\n") != strlen(note) &&
    (observed ? json_object_is_type(result, json_type_object) : !has_result) &&
    (!has_artifact || !la_artifact_validate(artifact, e));
  json_object_object_foreach(checked, key, value) {
    (void)value;
    if (strcmp(key, "schema") && strcmp(key, "session") && strcmp(key, "operation") &&
        strcmp(key, "decision") && strcmp(key, "note") && strcmp(key, "result") && strcmp(key, "artifact")) allowed = false;
  }
  json_object *unknown = NULL;
  if (observed && result && json_object_object_get_ex(result, "outcome_unknown", &unknown) && json_object_get_boolean(unknown))
    allowed = false;
  json_object_put(checked);
  if (!allowed) la_fail(e, "Report requires matching session/operation IDs, schema 1, a decision and a nonblank note; only observed includes an object result");
  return allowed ? 0 : -1;
}

json_object *la_reconcile_read(const char *path, const char *session, la_error *e) {
  if (!path || !*path || strlen(path) >= LA_PATH_LIMIT) { la_fail(e, "A bounded report file path is required"); return NULL; }
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  struct stat before, after;
  if (fd < 0 || fstat(fd, &before) || !S_ISREG(before.st_mode) || before.st_size < 0 ||
      (uint64_t)before.st_size > LA_RECONCILE_LIMIT) {
    if (fd >= 0) close(fd);
    la_fail(e, "Report must be a regular non-symlink file of at most 8192 bytes"); return NULL;
  }
  char bytes[LA_RECONCILE_LIMIT + 1]; size_t used = 0;
  bool failed = false;
  while (used < sizeof(bytes)) {
    ssize_t n = read(fd, bytes+used, sizeof(bytes)-used);
    if (!n) break;
    if (n < 0) { if (errno == EINTR) continue; failed = true; break; }
    used += (size_t)n;
  }
  if (fstat(fd, &after) || before.st_size != after.st_size || before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
      before.st_mtim.tv_nsec != after.st_mtim.tv_nsec || before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
      before.st_ctim.tv_nsec != after.st_ctim.tv_nsec) failed = true;
  close(fd);
  if (failed || used > LA_RECONCILE_LIMIT || used != (size_t)before.st_size) {
    la_fail(e, "Report changed during reading or exceeds its limit"); return NULL;
  }
  json_object *report = la_json(bytes, used, e);
  if (!report || la_reconcile_validate(report, session, e)) { json_object_put(report); return NULL; }
  return report;
}
