/* SPDX-License-Identifier: MIT */
#include "http_backend.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
  assert(argc == 3);
  bool expect_error = strcmp(argv[2], "valid") != 0;
  bool cancel = !strcmp(argv[2], "cancel");
  la_error e = {{0}};
  lie_agent_backend_ops ops;
  assert(!la_http_backend(&ops, argv[1], "fixture-secret", &e));
  lie_agent_backend_capabilities caps = {LIE_AGENT_BACKEND_ABI, sizeof(caps), 0, 0, 0};
  assert(!ops.capabilities(ops.context, &caps));
  assert(caps.flags & LIE_AGENT_CAP_TOOLS);
  assert(!(caps.flags & LIE_AGENT_CAP_RETIREMENT));
  const char *request = "{\"model\":\"fixture\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}";
  assert(!ops.admit(ops.context, 91, request, strlen(request)));
  assert(ops.admit(ops.context, 92, request, strlen(request)) == 1);
  assert(ops.close(ops.context) == 1);
  bool retired = false, turn = false, error = false;
  unsigned texts = 0, usages = 0, fragments = 0, reasonings = 0;
  uint64_t last = 0;
  for (unsigned i = 0; i < 2000 && !retired; ++i) {
    assert(!ops.progress(ops.context, 10));
    if (cancel) { assert(!ops.cancel(ops.context, 91)); cancel = false; }
    lie_agent_backend_event event;
    int rc = ops.next(ops.context, &event);
    assert(rc >= 0);
    if (!rc) continue;
    assert(event.operation == 91 && event.sequence == last + 1);
    last = event.sequence;
    assert(ops.close(ops.context) == 1);
    lie_agent_backend_event second;
    assert(ops.next(ops.context, &second) == -1);
    assert(!ops.progress(ops.context, 0));
    json_object *o = la_json(event.json, event.json_bytes, &e);
    assert(o);
    switch (event.kind) {
    case LIE_AGENT_EVENT_TEXT: ++texts; break;
    case LIE_AGENT_EVENT_REASONING: ++reasonings; break;
    case LIE_AGENT_EVENT_TOOL_DELTA: ++fragments; break;
    case LIE_AGENT_EVENT_USAGE: ++usages; break;
    case LIE_AGENT_EVENT_ERROR: assert(!turn); error = true; break;
    case LIE_AGENT_EVENT_TURN: {
      assert(!expect_error && !error);
      turn = true;
      json_object *message = NULL, *calls = NULL;
      assert(json_object_object_get_ex(o, "message", &message));
      assert(!strcmp(la_string(message, "content"), "hello world"));
      assert(!strcmp(la_string(message, "reasoning_content"), "plan"));
      assert(json_object_object_get_ex(message, "tool_calls", &calls));
      assert(json_object_array_length(calls) == 1);
      json_object *call = json_object_array_get_idx(calls, 0), *fn = NULL;
      assert(!strcmp(la_string(call, "id"), "call_1"));
      assert(json_object_object_get_ex(call, "function", &fn));
      assert(!strcmp(la_string(fn, "name"), "read_file"));
      assert(!strcmp(la_string(fn, "arguments"), "{\"path\":\"x.c\"}"));
      break;
    }
    case LIE_AGENT_EVENT_RETIRED:
      retired = true;
      assert(!strcmp(la_string(o, "scope"), "local_transport"));
      break;
    }
    json_object_put(o);
    ops.release(ops.context, &event);
  }
  assert(retired && error == expect_error && turn != expect_error);
  if (!expect_error) assert(texts == 2 && reasonings == 1 && fragments == 2 && usages == 1);
  assert(ops.cancel(ops.context, 91) == -1);
  assert(ops.admit(ops.context, 91, request, strlen(request)) == -1);
  assert(!ops.close(ops.context));
  puts("HTTP stream and event ownership passed.");
  return 0;
}
