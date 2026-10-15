/* SPDX-License-Identifier: MIT */
#include "debug_witness.h"
#include "server_internal.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static FILE *witness_file(connection *c, const char *suffix) {
  char name[160];
  int n = snprintf(name, sizeof(name), "%s.%s.json",
                   c->request.request_id, suffix);
  if (n < 0 || (size_t)n >= sizeof(name))
    return NULL;
  int fd = openat(c->owner->debug_request_fd, name,
                  O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
                  0600);
  if (fd < 0)
    return NULL;
  FILE *file = fdopen(fd, "w");
  if (!file)
    close(fd);
  return file;
}

void lie_http_debug_request_begin(connection *c) {
  if (c->owner->debug_request_fd < 0)
    return;
  FILE *file = witness_file(c, "request");
  bool ok = false;
  if (file) {
    const char *body = c->body ? c->body : "";
    ok = fwrite(body, 1, c->body_size, file) == c->body_size;
    if (fclose(file))
      ok = false;
  }
  c->request.debug_request_recorded = ok;
  if (!ok)
    fprintf(stderr, "LIE request witness: %s | request write failed\n",
            c->request.request_id);
}

static bool write_ids(connection *c, lie_job *job, bool prompt,
                      unsigned choice) {
  size_t needed = 0;
  lie_status rc = prompt ? lie_job_prompt_tokens(job, NULL, 0, &needed)
                         : lie_job_output_tokens(job, NULL, 0, &needed);
  if ((rc != LIE_OK && rc != LIE_BUFFER_SMALL) || needed > 1048576)
    return false;
  int32_t *ids = needed ? malloc(needed * sizeof(*ids)) : NULL;
  if (needed && !ids)
    return false;
  rc = prompt ? lie_job_prompt_tokens(job, ids, needed, &needed)
              : lie_job_output_tokens(job, ids, needed, &needed);
  if (rc != LIE_OK) {
    free(ids);
    return false;
  }
  char suffix[48];
  snprintf(suffix, sizeof(suffix), "%u.%s", choice,
           prompt ? "prompt" : "output");
  FILE *file = witness_file(c, suffix);
  bool ok = file && fputc('[', file) != EOF;
  for (size_t i = 0; ok && i < needed; ++i)
    ok = fprintf(file, "%s%d", i ? "," : "", ids[i]) >= 0;
  if (ok)
    ok = fputs("]\n", file) >= 0;
  if (file && fclose(file))
    ok = false;
  free(ids);
  return ok;
}

void lie_http_debug_request_end(connection *c) {
  if (!c->request.debug_request_recorded)
    return;
  unsigned count = c->request.choices
                       ? c->request.choice_count
                       : c->request.job ? 1 : 0;
  for (unsigned k = 0; k < count; ++k) {
    lie_job *job = c->request.choices
                       ? lie_choices_job(c->request.choices, k)
                       : c->request.job;
    lie_job_info info;
    lie_job_snapshot(job, &info);
    lie_job_completion_info completion;
    lie_job_completion_info_init(&completion);
    bool retired = info.retired &&
        lie_job_completion_snapshot(job, &completion, NULL) == LIE_OK &&
        completion.retired;
    bool ids = retired && info.prepared && write_ids(c, job, true, k) &&
               write_ids(c, job, false, k);
    json_object *record = json_object_new_object();
    if (!record)
      continue;
    json_object_object_add(record, "schema",
        json_object_new_string("synapse-lie.request-witness.v1"));
    json_object_object_add(record, "request_id",
        json_object_new_string(c->request.request_id));
    json_object_object_add(record, "route", json_object_new_string(c->url));
    json_object_object_add(record, "retired", json_object_new_boolean(retired));
    json_object_object_add(record, "physical_ids_complete",
                           json_object_new_boolean(ids));
    json_object_object_add(record, "job_id",
                           json_object_new_uint64(completion.job_id));
    json_object_object_add(record, "terminal_token",
        completion.terminal_token >= 0
            ? json_object_new_int(completion.terminal_token)
            : NULL);
#define WITNESS_FIELD(name) \
    json_object_object_add(record, #name, json_object_new_uint64(info.name))
    WITNESS_FIELD(prompt_tokens);
    WITNESS_FIELD(cached_tokens);
    WITNESS_FIELD(live_cached_tokens);
    WITNESS_FIELD(output_tokens);
    WITNESS_FIELD(output_token_limit);
    WITNESS_FIELD(reasoning_tokens);
    WITNESS_FIELD(reasoning_token_limit);
    WITNESS_FIELD(forced_reasoning_tokens);
    WITNESS_FIELD(prefill_tokens);
    WITNESS_FIELD(prefill_calls);
    WITNESS_FIELD(prefill_ns);
    WITNESS_FIELD(decode_ns);
    WITNESS_FIELD(cache_restore_ns);
    WITNESS_FIELD(cache_capture_ns);
#undef WITNESS_FIELD
    json_object_object_add(record, "finish",
                           json_object_new_int(info.finish));
    char suffix[48];
    snprintf(suffix, sizeof(suffix), "%u.witness", k);
    FILE *file = witness_file(c, suffix);
    bool saved = file &&
        fputs(json_object_to_json_string_ext(record, JSON_C_TO_STRING_PLAIN),
              file) >= 0;
    if (file && fclose(file))
      saved = false;
    json_object_put(record);
    printf("LIE request witness: %s | choice %u | retired %s | physical IDs %s | metadata %s\n",
           c->request.request_id, k, retired ? "yes" : "no",
           ids ? "saved" : "unavailable", saved ? "saved" : "write failed");
    fflush(stdout);
  }
}
