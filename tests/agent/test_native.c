/* SPDX-License-Identifier: MIT */
/* Synthetic owner/lifetime contracts only. No weights, numerical forward or GPU. */
#include "native_backend.h"
#include "fake_executor.h"
#include "run.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void pause_short(void) {
  struct timespec delay = {0, 1000000}; nanosleep(&delay, NULL);
}

static void state(lie_core *core, lie_core_state wanted) {
  for (unsigned i = 0; i < 5000; ++i) {
    lie_core_info info; lie_core_snapshot(core, &info);
    if (info.state == wanted) return;
    pause_short();
  }
  assert(!"Owner state deadline");
}

static lie_core *create(void) {
  lie_core_options options = {.model_path = ":fixture:", .context = 1024, .chunk = 2, .max_active = 1};
  lie_core *core = lie_core_create(&options); assert(core);
  return core;
}

static lie_agent_backend_ops adapter(lie_core *core) {
  lie_agent_backend_ops ops; la_error e = {{0}};
  assert(!la_native_backend(&ops, core, "fixture", &e));
  lie_agent_backend_capabilities caps = {LIE_AGENT_BACKEND_ABI, sizeof(caps), 0, 0, 0};
  assert(!ops.capabilities(ops.context, &caps));
  assert(caps.flags & LIE_AGENT_CAP_RETIREMENT);
  return ops;
}

static void admit(lie_agent_backend_ops *ops, uint64_t operation, const char *text, bool tools) {
  json_object *request = json_object_new_object(), *messages = json_object_new_array(), *message = json_object_new_object();
  json_object_object_add(request, "model", json_object_new_string("fixture"));
  json_object_object_add(request, "stream", json_object_new_boolean(true));
  json_object_object_add(request, "max_tokens", json_object_new_int(512));
  if (!strncmp(text, "REASONING", 9))
    json_object_object_add(request, "reasoning_effort", json_object_new_string("high"));
  json_object_object_add(message, "role", json_object_new_string("user"));
  json_object_object_add(message, "content", json_object_new_string(text));
  json_object_array_add(messages, message); json_object_object_add(request, "messages", messages);
  if (tools) {
    la_error e = {{0}};
    const char *wire = "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},"
      "\"offset\":{\"type\":\"integer\"},\"options\":{\"type\":\"object\"}},\"required\":[\"path\"],\"additionalProperties\":false}}}]";
    json_object *catalog = la_json(wire, strlen(wire), &e); assert(catalog);
    json_object_object_add(request, "tools", catalog);
  }
  const char *wire = json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN);
  assert(!ops->admit(ops->context, operation, wire, strlen(wire)));
  assert(ops->admit(ops->context, operation + 1, wire, strlen(wire)) == 1);
  json_object_put(request);
  assert(ops->close(ops->context) == 1);
}

static void consume(lie_agent_backend_ops *ops, uint64_t operation, bool error, unsigned calls, bool reasoning) {
  bool retired = false, turn = false, failed = false;
  unsigned fragments = 0, reasonings = 0; uint64_t sequence = 0;
  for (unsigned i = 0; i < 5000 && !retired; ++i) {
    assert(!ops->progress(ops->context, 1));
    lie_agent_backend_event event;
    int rc = ops->next(ops->context, &event); assert(rc >= 0);
    if (!rc) continue;
    assert(event.operation == operation && event.sequence == ++sequence);
    assert(ops->close(ops->context) == 1);
    lie_agent_backend_event second;
    assert(ops->next(ops->context, &second) == -1);
    assert(!ops->progress(ops->context, 0));
    la_error e = {{0}};
    json_object *o = la_json(event.json, event.json_bytes, &e); assert(o);
    if (event.kind == LIE_AGENT_EVENT_TOOL_DELTA) ++fragments;
    if (event.kind == LIE_AGENT_EVENT_REASONING) ++reasonings;
    if (event.kind == LIE_AGENT_EVENT_ERROR) { assert(!turn); failed = true; }
    if (event.kind == LIE_AGENT_EVENT_TURN) {
      assert(!error && !failed && !turn); turn = true;
      json_object *message = NULL, *array = NULL;
      assert(json_object_object_get_ex(o, "message", &message));
      json_object_object_get_ex(message, "tool_calls", &array);
      assert((array ? json_object_array_length(array) : 0) == calls);
      if (calls) {
        assert(fragments >= 2);
        json_object *call = json_object_array_get_idx(array, 0), *function = NULL;
        assert(json_object_object_get_ex(call, "function", &function));
        assert(!strcmp(la_string(function, "name"), "read"));
        const char *arguments = la_string(function, "arguments");
        json_object *args = la_json(arguments, strlen(arguments), &e); assert(args);
        assert(!strcmp(la_string(args, "path"), "  caffè 🙂.txt  "));
        json_object_put(args);
      }
    }
    if (event.kind == LIE_AGENT_EVENT_RETIRED) {
      retired = true;
      assert(!strcmp(la_string(o, "scope"), "native_job"));
      json_object *value = NULL;
      assert(json_object_object_get_ex(o, "job_retired", &value) && json_object_get_boolean(value));
      assert(json_object_object_get_ex(o, "model_retired", &value) && !json_object_get_boolean(value));
    }
    json_object_put(o);
    lie_agent_backend_event stale = event; ++stale.sequence;
    ops->release(ops->context, &stale);
    assert(ops->next(ops->context, &second) == -1);
    ops->release(ops->context, &event);
    assert(!event.json);
  }
  assert(retired && failed == error && turn != error);
  if (reasoning) assert(reasonings > 0);
  assert(ops->cancel(ops->context, operation) == -1);
}

static void cancellation(void) {
  lie_core *core = create(); state(core, LIE_READY);
  lie_agent_backend_ops ops = adapter(core);
  fake_barrier_arm_phase(FAKE_PREFILL);
  admit(&ops, 41, "normal", false);
  assert(!ops.progress(ops.context, 0));
  fake_barrier_wait();
  assert(ops.cancel(ops.context, 40) == -1);
  assert(!ops.cancel(ops.context, 41));
  for (unsigned i = 0; i < 32; ++i) {
    assert(!ops.progress(ops.context, 0));
    lie_agent_backend_event event;
    assert(!ops.next(ops.context, &event));
    assert(ops.close(ops.context) == 1);
  }
  fake_barrier_release();
  consume(&ops, 41, true, 0, false);
  assert(!ops.close(ops.context));
  lie_core_stop(core); state(core, LIE_STOPPED); lie_core_destroy(core);
}

static void cancelled_admission(void) {
  lie_core *core = create();
  lie_agent_backend_ops ops = adapter(core);
  admit(&ops, 61, "normal", false);
  assert(!ops.cancel(ops.context, 61));
  bool failed = false, retired = false;
  for (unsigned i = 0; i < 32 && !retired; ++i) {
    assert(!ops.progress(ops.context, 0));
    lie_agent_backend_event event;
    if (!ops.next(ops.context, &event)) continue;
    if (event.kind == LIE_AGENT_EVENT_ERROR) failed = true;
    if (event.kind == LIE_AGENT_EVENT_RETIRED) {
      assert(strstr(event.json, "native_admission")); retired = true;
    }
    assert(event.kind != LIE_AGENT_EVENT_TURN);
    ops.release(ops.context, &event);
  }
  assert(failed && retired && !ops.close(ops.context));
  lie_core_stop(core); state(core, LIE_STOPPED); lie_core_destroy(core);
}

static void agent_loop(void) {
  fake_calls_reset();
  char root[] = "/tmp/lie-agent-native-XXXXXX", state_root[LA_PATH_LIMIT], path[LA_PATH_LIMIT];
  assert(mkdtemp(root)); la_error e = {{0}};
  assert(!la_join(state_root, root, "state", &e));
  assert(!la_join(path, root, "fixture.txt", &e));
  FILE *file = fopen(path, "w"); assert(file);
  assert(fputs("NATIVE-CPU-FIXTURE\n", file) >= 0 && !fclose(file));
  sqlite3 *index = NULL;
  assert(!la_index_open(state_root, &index, &e));
  char workspace[LA_ID_BYTES], id[LA_ID_BYTES];
  assert(!la_workspace(index, root, workspace, &e));
  assert(!la_session_create(state_root, index, workspace, "Native CPU fixture", root, id, &e));
  sqlite3_close(index);
  la_store store; assert(!la_store_open(&store, state_root, id, &e));
  lie_core *core = create(); lie_agent_backend_ops ops = adapter(core);
  uint64_t operation = 0;
  la_run_options options = {.workspace = root, .model = "fixture", .prompt = "AGENT-NATIVE-SCRIPT",
    .max_turns = 4, .max_tokens = 512, .jsonl = true, .backend = &ops,
    .backend_name = "native-fixture", .operation_counter = &operation};
  assert(!la_run(&store, &options, &e));
  assert(operation == 2);
  json_object *history = la_store_history(&store, &e);
  assert(history && json_object_array_length(history) == 4);
  assert(!strcmp(la_string(json_object_array_get_idx(history, 2), "role"), "tool"));
  assert(strstr(la_string(json_object_array_get_idx(history, 2), "content"), "NATIVE-CPU-FIXTURE"));
  json_object_put(history);
  options.prompt = "Follow up without replacing the native owner";
  assert(!la_run(&store, &options, &e));
  assert(operation == 3);
  history = la_store_history(&store, &e);
  assert(history && json_object_array_length(history) == 6);
  json_object_put(history);
  assert(!ops.close(ops.context) && fake_calls_snapshot().model_close == 0);
  lie_core_stop(core); state(core, LIE_STOPPED); lie_core_destroy(core);
  assert(fake_calls_snapshot().model_close == 1);
  la_store_close(&store);
  assert(!unlink(path));
  char sessions[LA_PATH_LIMIT], session[LA_PATH_LIMIT];
  assert(!la_join(sessions, state_root, "sessions", &e));
  assert(!la_join(session, sessions, id, &e));
  const char *files[] = {"journal.sqlite", "owner.lock"};
  for (unsigned i = 0; i < 2; ++i) {
    assert(!la_join(path, session, files[i], &e) && !unlink(path));
  }
  assert(!la_join(path, session, "artifacts", &e) && !rmdir(path));
  assert(!rmdir(session) && !rmdir(sessions));
  assert(!la_join(path, state_root, "index.sqlite", &e) && !unlink(path));
  assert(!la_join(path, state_root, "quota.sqlite", &e) && !unlink(path));
  assert(!la_join(path, state_root, "lifecycle.lock", &e) && !unlink(path));
  assert(!rmdir(state_root) && !rmdir(root));
}

int main(void) {
  fake_calls_reset();
  lie_core *core = create();
  lie_agent_backend_ops ops = adapter(core);
  const char *duplicate = "{\"model\":\"fixture\",\"model\":\"fixture\"}";
  assert(ops.admit(ops.context, 1, duplicate, strlen(duplicate)) == -1);
  admit(&ops, 1, "normal", false); consume(&ops, 1, false, 0, false);
  const char *valid = "{\"model\":\"fixture\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"normal\"}]}";
  assert(ops.admit(ops.context, 1, valid, strlen(valid)) == -1);
  admit(&ops, 2, "TOOL", true); consume(&ops, 2, false, 1, false);
  admit(&ops, 3, "REASONING", false); consume(&ops, 3, false, 0, true);
  const char *bad[] = {"TOOL-TRUNCATED", "TOOL-UNKNOWN", "TOOL-DUPLICATE", "TOOL-JSON-BAD"};
  for (unsigned i = 0; i < sizeof(bad)/sizeof(*bad); ++i) {
    admit(&ops, 10+i, bad[i], true); consume(&ops, 10+i, true, 0, false);
  }
  assert(!ops.close(ops.context));
  assert(fake_calls_snapshot().model_close == 0); /* The adapter only borrows. */
  fake_retained_model_close(1, false);
  lie_core_stop(core); state(core, LIE_FAILED);
  lie_core_retirement_info retirement; lie_core_retirement_info_init(&retirement);
  lie_error e = {0};
  assert(lie_core_retirement_snapshot(core, &retirement, &e) == LIE_OK);
  assert(retirement.blocked && retirement.model_retained);
  assert(lie_core_retirement_retry(core, &e) == LIE_OK);
  state(core, LIE_STOPPED);
  lie_core_info info; lie_core_snapshot(core, &info);
  assert(strstr(info.error, "synthetic_retained_model_close_failure"));
  lie_core_destroy(core);
  cancellation(); cancelled_admission(); agent_loop();
  puts("Native adapter: shared owner, bounded loans, validated turns, cancellation/retirement and retained model close passed (NOT-INFERENCE).");
  return 0;
}
