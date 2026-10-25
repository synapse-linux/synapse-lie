/* SPDX-License-Identifier: MIT */
/* Test-only extension of our synthetic executor; never linked into lie-agent.
 * Scripted bytes exercise the common journal/tool loop, not model inference. */
#include <unistd.h>
#include <json-c/json.h>
#define lie_model_chat_tokens_ex fixture_chat_tokens_original
#define lie_sequence_prefill fixture_sequence_prefill_original
#define lie_backend_open fixture_backend_open_original
#define lie_backend_open_batch fixture_backend_open_batch_original
#if defined(__clang__)
#pragma clang diagnostic push
/* The shared fixture intentionally concatenates two tool calls in one array
 * element. Keep its existing malformed/parallel-call script byte-identical. */
#pragma clang diagnostic ignored "-Wstring-concatenation"
#endif
#include "../fake_executor.c"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#undef lie_model_chat_tokens_ex
#undef lie_sequence_prefill
#undef lie_backend_open
#undef lie_backend_open_batch

static void host_faults(void) {
  static _Thread_local bool configured;
  if (configured) return;
  configured = true;
  if (getenv("LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE")) fake_retained_model_close(1, false);
}
static _Thread_local char artifact_read_call[512];

lie_status lie_backend_open(const char *path, const lie_model_options *options,
                             lie_model **model, lie_error *e) {
  host_faults(); return fixture_backend_open_original(path, options, model, e);
}

lie_status lie_backend_open_batch(const char *path, const lie_model_options *options,
                                   uint32_t width, lie_model **model, lie_error *e) {
  host_faults(); return fixture_backend_open_batch_original(path, options, width, model, e);
}

lie_status lie_model_chat_tokens_ex(lie_model *model, const lie_chat_template *chat,
                                     int32_t *tokens, size_t capacity, size_t *needed, lie_error *e) {
  for (size_t i = 0; chat && i < chat->count; ++i) {
    if (chat->messages[i].role == LIE_CHAT_SYSTEM &&
        strstr(chat->messages[i].content, "Summarize conversation source data for a coding agent.")) {
      owner(model); *needed = 4;
      if (capacity < 4) return LIE_BUFFER_SMALL;
      tokens[0] = 203; tokens[1] = tokens[2] = tokens[3] = 10; return LIE_OK;
    }
  }
  for (size_t i = 0; chat && i < chat->count; ++i) {
    if (chat->messages[i].role != LIE_CHAT_USER || strcmp(chat->messages[i].content, "AGENT-NATIVE-ARTIFACT")) continue;
    owner(model); *needed = 4;
    if (capacity < 4) return LIE_BUFFER_SMALL;
    tokens[0] = 204;
    if (chat->count > i+1) {
      const lie_chat_message *last = &chat->messages[chat->count-1];
      tokens[0] = 206;
      if (last->role == LIE_CHAT_TOOL) {
        json_object *result = json_tokener_parse(last->content), *external = NULL, *ref = NULL, *hash = NULL;
        assert(result);
        if (json_object_object_get_ex(result, "external_result", &external) && json_object_get_boolean(external)) {
          assert(json_object_object_get_ex(result, "artifact", &ref) && json_object_object_get_ex(ref, "sha256", &hash));
          const char *digest = json_object_get_string(hash); assert(digest && strlen(digest) == 64 && strspn(digest, "0123456789abcdef") == 64);
          int n = snprintf(artifact_read_call, sizeof(artifact_read_call),
            "<tool_call>{\"name\":\"read_artifact\",\"arguments\":{\"sha256\":\"%s\",\"offset\":0,\"limit\":512}}</tool_call>", digest);
          assert(n > 0 && (size_t)n < sizeof(artifact_read_call)); tokens[0] = 205;
        } else {
          json_object *registered = NULL; assert(json_object_object_get_ex(result, "registered", &registered) && json_object_get_boolean(registered));
        }
        json_object_put(result);
      }
    }
    tokens[1] = tokens[2] = tokens[3] = 10; return LIE_OK;
  }
  for (size_t n = chat ? chat->count : 0; n; --n) {
    size_t i = n-1;
    if (chat->messages[i].role == LIE_CHAT_USER && !strcmp(chat->messages[i].content,"AGENT-NATIVE-CODEMODE")) {
      owner(model); *needed = 4;
      if (capacity < 4) return LIE_BUFFER_SMALL;
      tokens[0] = chat->count > i+1 ? 208 : 207;
      tokens[1] = tokens[2] = tokens[3] = 10; return LIE_OK;
    }
  }
  for (size_t n = chat ? chat->count : 0; n; --n) {
    size_t i = n-1;
    if (chat->messages[i].role == LIE_CHAT_USER && !strcmp(chat->messages[i].content,"AGENT-NATIVE-MCP")) {
      owner(model); *needed = 4;
      if (capacity < 4) return LIE_BUFFER_SMALL;
      tokens[0] = chat->count > i+1 ? 210 : 209;
      tokens[1] = tokens[2] = tokens[3] = 10; return LIE_OK;
    }
  }
  size_t first = 0;
  while (chat && first < chat->count && (chat->messages[first].role != LIE_CHAT_USER ||
         strcmp(chat->messages[first].content, "AGENT-NATIVE-SCRIPT"))) ++first;
  if (chat && first < chat->count) {
    owner(model); *needed = 4;
    if (capacity < 4) return LIE_BUFFER_SMALL;
    if (chat->count-first > 1) {
      if (chat->messages[chat->count-1].role == LIE_CHAT_TOOL)
        assert(strstr(chat->messages[chat->count-1].content, "NATIVE-CPU-FIXTURE"));
      tokens[0] = 202;
    } else tokens[0] = 201;
    tokens[1] = tokens[2] = tokens[3] = 10;
    return LIE_OK;
  }
  return fixture_chat_tokens_original(model, chat, tokens, capacity, needed, e);
}

lie_status lie_sequence_prefill(lie_sequence *sequence, const int32_t *tokens,
                                 size_t count, lie_error *e) {
  lie_status rc = fixture_sequence_prefill_original(sequence, tokens, count, e);
  const char *gate = getenv("LIE_AGENT_FIXTURE_PREFILL_GATE");
  if (rc == LIE_OK && count && tokens[0] == 201 && gate) {
    char entered[4096];
    int size = snprintf(entered, sizeof(entered), "%s.entered", gate);
    assert(size > 0 && (size_t)size < sizeof(entered));
    FILE *file = fopen(entered, "w"); assert(file && !fclose(file));
    while (access(gate, F_OK) && !atomic_load(&sequence->cancelled)) {
      struct timespec delay = {0, 10000000}; nanosleep(&delay, NULL);
    }
    if (atomic_load(&sequence->cancelled)) return LIE_CANCELLED;
  }
  if (rc == LIE_OK && count && tokens[0] == 201)
    sequence->constrained_output = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"fixture.txt\"}}</tool_call>";
  if (rc == LIE_OK && count && tokens[0] == 202)
    sequence->constrained_output = "Native CPU fixture completed.";
  if (rc == LIE_OK && count && tokens[0] == 203)
    sequence->constrained_output = "Synthetic summary: preserve task, original results and uncertainty.";
  if (rc == LIE_OK && count && tokens[0] == 204)
    sequence->constrained_output = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"fixture.txt\"}}</tool_call>";
  if (rc == LIE_OK && count && tokens[0] == 205)
    sequence->constrained_output = artifact_read_call;
  if (rc == LIE_OK && count && tokens[0] == 206)
    sequence->constrained_output = "Native CPU artifact fixture completed.";
  if (rc == LIE_OK && count && (tokens[0] == 207 || tokens[0] == 209)) {
    static char call[65536];
    const char *path = getenv(tokens[0] == 207 ? "LIE_AGENT_FIXTURE_CODEMODE_CALL" : "LIE_AGENT_FIXTURE_MCP_CALL"); assert(path);
    FILE *file = fopen(path,"rb"); assert(file);
    size_t bytes = fread(call,1,sizeof(call)-1,file);
    assert(bytes && bytes < sizeof(call)-1 && !ferror(file) && !fclose(file));
    call[bytes] = 0; sequence->constrained_output = call;
  }
  if (rc == LIE_OK && count && tokens[0] == 208)
    sequence->constrained_output = "Native CPU codemode fixture completed.";
  if (rc == LIE_OK && count && tokens[0] == 210)
    sequence->constrained_output = "Native CPU MCP fixture completed.";
  return rc;
}
