/* SPDX-License-Identifier: MIT */
/* Pressure policy, persistence and owned metadata; NOT-INFERENCE. */
#include "../src/prefix_cache.h"
#include "../src/state_codec.h"
#include "fake_executor.h"
#include "lie/core.h"
#include <assert.h>
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static lie_retention_candidate candidate(const void *p, size_t i, bool score) {
  (void)score;
  return ((const lie_retention_candidate *)p)[i];
}
static void pressure(void) {
  lie_cache_metadata m[5] = {0},
                     incoming = {.retention = LIE_CACHE_RETENTION_BACKGROUND};
  lie_retention_candidate c[5];
  for (unsigned i = 0; i < 5; ++i) {
    m[i].retention = LIE_CACHE_RETENTION_FOREGROUND;
    m[i].last_used = 10 + i;
    memset(m[i].session_sha, 'a', 40);
    c[i] = (lie_retention_candidate){.metadata = &m[i],
                                     .tokens = 60,
                                     .age = i,
                                     .score = 10 - i,
                                     .present = true,
                                     .eligible = true};
  }
  m[4].session_sha[0] = 0;
  m[4].retention = LIE_CACHE_RETENTION_BACKGROUND;
  /* Existing session sum == context: ordinary class policy, not a quota.
   * The new checkpoint's tokens do not count toward the session window. */
  assert(lie_retention_victim(c, 5, candidate, true, 240, &incoming) == 4);
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) == 0);
  c[0].present = false;
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) == 4);
  c[0].present = true;
  c[0].eligible = false;
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) == 1);
  c[0].eligible = true;
  m[0].retention = LIE_CACHE_RETENTION_STABLE_PREFIX;
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) == 4);
  c[4].present = false;
  /* Background may fall back to oldest foreground, but not stable/legacy. */
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) == 1);
  for (unsigned i = 1; i < 4; ++i)
    m[i].retention = LIE_CACHE_RETENTION_STABLE_PREFIX;
  assert(lie_retention_victim(c, 5, candidate, true, 239, &incoming) ==
         SIZE_MAX);
  assert(lie_retention_victim(c, 5, candidate, false, 239, &incoming) ==
         (LIE_CACHE_UTILITY ? 3u : 0u));
  assert(lie_retention_promote(LIE_CACHE_RETENTION_FOREGROUND,
                               LIE_CACHE_RETENTION_BACKGROUND) ==
         LIE_CACHE_RETENTION_FOREGROUND);
}
static lie_store_result take(lie_store *s) {
  lie_store_result r = {0};
  for (unsigned i = 0; i < 5000; ++i) {
    if (lie_store_take(s, &r))
      return r;
    struct pollfd p = {lie_store_fd(s), POLLIN, 0};
    assert(poll(&p, 1, 1) >= 0);
  }
  assert(!"store deadline");
  return r;
}
static lie_state *checkpoint(lie_model *m, int32_t value, int32_t tokens[100]) {
  lie_sequence *s = NULL;
  lie_error e = {0};
  lie_state_layout l;
  uint64_t bytes = 0;
  lie_state *state = NULL;
  tokens[0] = 0;
  for (unsigned i = 1; i < 100; ++i)
    tokens[i] = value;
  assert(lie_sequence_create(m, &s, &e) == LIE_OK);
  for (unsigned i = 4; i <= 100; i += 4)
    assert(lie_sequence_prefill(s, tokens, i, &e) == LIE_OK);
  assert(lie_state_plan(s, &l, &bytes, &e) == LIE_OK &&
         lie_state_capture(s, &l, bytes, &state, &e) == LIE_OK);
  assert(lie_sequence_close(&s, &e) == LIE_OK);
  return state;
}
static void disk_pressure(lie_model *model) {
  char base[] = "/tmp/lie-session-store-XXXXXX";
  assert(mkdtemp(base));
  char directory[256];
  snprintf(directory, sizeof(directory), "%s/store", base);
  lie_store_options o = {.directory = directory,
                         .quota_bytes = 8192,
                         .staging_bytes = 1u << 20,
                         .prioritize_retention = true};
  lie_store *store = NULL;
  lie_error e = {0};
  lie_state_identity id = {{7}};
  int32_t tokens[3][100];
  lie_state *states[3];
  for (unsigned i = 0; i < 3; ++i)
    states[i] = checkpoint(model, 10 + (int32_t)i, tokens[i]);
  uint64_t domain = lie_state_description(states[0])->domain;
  assert(lie_store_open(&o, &id, domain, &store, &e) == LIE_OK);
  for (unsigned i = 0; i < 3; ++i) {
    lie_cache_metadata m = {.retention = i ? LIE_CACHE_RETENTION_BACKGROUND
                                           : LIE_CACHE_RETENTION_FOREGROUND,
                            .created_at = 10 + i,
                            .last_used = 10 + i,
                            .text = (const char *[]){"A", "B", "C"}[i],
                            .text_bytes = 1};
    memset(m.session_sha, i == 2 ? 'b' : 'a', 40);
    assert(lie_store_write_ex(store, states[i], &m));
    lie_store_result r = take(store);
    lie_store_result_release(store, &r);
  }
  lie_prefix_cache ram;
  lie_prefix_cache_init(&ram, lie_state_bytes(states[0]) + 64);
  ram.prioritize_retention = true;
  lie_cache_metadata anchor = {.retention = LIE_CACHE_RETENTION_STABLE_PREFIX};
  lie_cache_metadata task = {.retention = LIE_CACHE_RETENTION_BACKGROUND};
  lie_prefix_cache_insert_ex(&ram, states[0], &anchor);
  lie_prefix_cache_insert_ex(&ram, states[1], &task);
  assert(ram.info.entries == 1 && ram.info.skipped == 1 && !ram.info.evictions);
  assert(lie_prefix_cache_find(&ram, tokens[0], 100) &&
         !lie_prefix_cache_find(&ram, tokens[1], 100));
  lie_prefix_cache_clear(&ram);
  lie_store_info info;
  lie_store_snapshot(store, &info);
  assert(info.entries == 2 && info.evictions == 1 && !info.errors &&
         !info.skipped);
  /* A+B exceeded one context before admission: oldest A is evicted despite
   * being foreground, while B's shorter session total now fits the window. */
  assert(lie_store_read(store, tokens[0], 100, 4));
  lie_store_result r = take(store);
  assert(!r.state);
  lie_store_result_release(store, &r);
  assert(lie_store_read(store, tokens[1], 100, 4));
  r = take(store);
  assert(r.state && r.metadata.session_sha[0] == 'a');
  lie_store_result_release(store, &r);
  lie_store_close(&store);
  assert(lie_store_open(&o, &id, domain, &store, &e) == LIE_OK);
  assert(lie_store_read(store, tokens[1], 100, 4));
  r = take(store);
  assert(r.state && r.metadata.retention == LIE_CACHE_RETENTION_BACKGROUND);
  lie_store_result_release(store, &r);
  lie_store_close(&store);
  DIR *d = opendir(directory);
  assert(d);
  struct dirent *file;
  while ((file = readdir(d)))
    if (strcmp(file->d_name, ".") && strcmp(file->d_name, ".."))
      assert(!unlinkat(dirfd(d), file->d_name, 0));
  closedir(d);
  assert(!rmdir(directory));
  /* A stable prefix is protected: an optional background checkpoint is
   * skipped under pressure, rather than reported as an I/O failure. */
  o.quota_bytes = 4096;
  assert(lie_store_open(&o, &id, domain, &store, &e) == LIE_OK);
  lie_cache_metadata stable = {.retention = LIE_CACHE_RETENTION_STABLE_PREFIX,
                               .text = "stable",
                               .text_bytes = 6};
  assert(lie_store_write_ex(store, states[0], &stable));
  r = take(store);
  lie_store_result_release(store, &r);
  lie_cache_metadata background = {.retention = LIE_CACHE_RETENTION_BACKGROUND,
                                   .text = "task",
                                   .text_bytes = 4};
  assert(lie_store_write_ex(store, states[1], &background));
  r = take(store);
  lie_store_result_release(store, &r);
  lie_store_snapshot(store, &info);
  assert(info.entries == 1 && info.skipped == 1 && !info.evictions &&
         !info.errors);
  lie_store_close(&store);
  d = opendir(directory);
  assert(d);
  while ((file = readdir(d)))
    if (strcmp(file->d_name, ".") && strcmp(file->d_name, ".."))
      assert(!unlinkat(dirfd(d), file->d_name, 0));
  closedir(d);
  assert(!rmdir(directory) && !rmdir(base));
  for (unsigned i = 0; i < 3; ++i)
    lie_state_destroy(&states[i]);
}
int main(void) {
  pressure();
  lie_cache_policy policy;
  lie_cache_policy_init(&policy);
  assert(!policy.prioritize_retention);
  assert(lie_cache_policy_option(&policy, "--kv-cache-priority",
                                 "multiagent") == 1 &&
         policy.prioritize_retention);
  assert(lie_cache_policy_option(&policy, "--kv-cache-priority", "invalid") ==
         -1);
  lie_model_options o = {LIE_EXECUTOR_ABI, sizeof(o), 128, 4, LIE_ROPE_NATIVE};
  lie_model *model = NULL;
  lie_sequence *s = NULL;
  lie_error error = {0};
  assert(lie_backend_open(":fixture:", &o, &model, &error) == LIE_OK);
  assert(lie_sequence_create(model, &s, &error) == LIE_OK);
  const int32_t tokens[] = {0, 1, 2, 3};
  assert(lie_sequence_prefill(s, tokens, 4, &error) == LIE_OK);
  lie_prefix_cache ram;
  lie_prefix_cache_init(&ram, 1u << 20);
  ram.prioritize_retention = true;
  const unsigned char trailer[] = {0, 1, 255};
  lie_cache_metadata m = {.reason = LIE_CACHE_COLD,
                          .retention = LIE_CACHE_RETENTION_BACKGROUND,
                          .text = "abcd",
                          .text_bytes = 4,
                          .trailer = trailer,
                          .trailer_bytes = sizeof(trailer)};
  memcpy(m.session_sha, "a9993e364706816aba3e25717850c26c9cd0d89d", 41);
  assert(lie_prefix_cache_capture_ex(&ram, s, tokens, 4, &m, &error) == LIE_OK);
  lie_state *state = lie_prefix_cache_find(&ram, tokens, 4);
  assert(state);
  const lie_cache_metadata *owned = lie_prefix_cache_record(&ram, state);
  assert(owned);
  m.session_sha[0] = 'b';
  assert(owned->session_sha[0] == 'a'); /* No borrower aliases. */
  m = *owned;
  m.text = "abcd";
  m.trailer = trailer;
  lie_state_identity id = {{9}};
  char file[] = "/tmp/lie-session-state-XXXXXX";
  int fd = mkstemp(file);
  assert(fd >= 0);
  assert(lie_state_file_write_ex(fd, &id, state, &m, NULL));
  assert(lie_state_file_touch(fd, &id, 7, 99));
  lie_cache_metadata restored = {0};
  assert(lie_state_file_metadata(fd, &id, 1u << 20, &restored));
  assert(restored.hits == 7 && restored.last_used == 99 &&
         restored.retention == m.retention);
  assert(!strcmp(restored.session_sha, m.session_sha) &&
         restored.trailer_bytes == sizeof(trailer));
  assert(!memcmp(restored.trailer, trailer, sizeof(trailer)));
  lie_state *copy = lie_state_file_read(
      fd, &id, lie_state_description(state)->domain, 1u << 20, NULL);
  assert(copy);
  lie_state_destroy(&copy);
  lie_cache_metadata_clear(&restored);
  /* The provenance extension is digest-bound; corrupting it refuses restore. */
  unsigned char byte = 'z';
  uint64_t payload = 0, aux = 0;
  if (lie_state_description(state)->format != LIE_STATE_ALIGNED)
    assert(lie_state_kvc_parts(lie_state_description(state), &payload, &aux));
  off_t at = lie_state_description(state)->format == LIE_STATE_ALIGNED
                 ? (off_t)(lie_state_file_bytes(state) + 64 + 4)
                 : (off_t)(52 + m.text_bytes + payload + 4);
  assert(pwrite(fd, &byte, 1, at) == 1 &&
         !lie_state_file_read(fd, &id, lie_state_description(state)->domain,
                              1u << 20, NULL));
  assert(!close(fd) && !unlink(file));
  /* Retention promotion keeps existing foreground data when a subagent shares
   * an identical compatible prefix. Affinity does not change lookup scope. */
  m.retention = LIE_CACHE_RETENTION_FOREGROUND;
  assert(lie_prefix_cache_capture_ex(&ram, s, tokens, 4, &m, &error) == LIE_OK);
  m.retention = LIE_CACHE_RETENTION_BACKGROUND;
  memset(m.session_sha, 'c', 40);
  assert(lie_prefix_cache_capture_ex(&ram, s, tokens, 4, &m, &error) == LIE_OK);
  owned = lie_prefix_cache_record(&ram, state);
  assert(owned->retention == LIE_CACHE_RETENTION_FOREGROUND &&
         owned->session_sha[0] == 'c');
  lie_prefix_cache_clear(&ram);
  disk_pressure(model);
  assert(lie_sequence_close(&s, &error) == LIE_OK &&
         lie_model_close(&model, &error) == LIE_OK);
  puts("Session retention, immutable RAM metadata and checkpoint round trip: "
       "PASS (NOT-INFERENCE)");
}
