/* SPDX-License-Identifier: MIT */
/* Native protocol/state fixtures. No weights or GPU inference. */
#include "bench_native.h"
#include "lie/tools.h"
#include <arpa/inet.h>
#include <curl/curl.h>
#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
static pid_t owned = -1;
static char witness_directory[4096];
static void require(bool ok, const char *why) {
  if (!ok) {
    fprintf(stderr, "OpenAI HTTP: %s\n", why);
    exit(1);
  }
}
static void pause_ms(void) {
  struct timespec t = {0, 10000000};
  nanosleep(&t, NULL);
}
static void cleanup(void) {
  if (owned > 0) {
    kill(owned, SIGTERM);
    int status = 0;
    for (unsigned i = 0; i < 500; ++i) {
      pid_t r = waitpid(owned, &status, WNOHANG);
      if (r == owned) {
        owned = -1;
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
                "server clean shutdown");
        return;
      }
      pause_ms();
    }
    kill(owned, SIGKILL);
    waitpid(owned, &status, 0);
    owned = -1;
    require(false, "shutdown deadline");
  }
}
static unsigned reserve(int *fd) {
  *fd = socket(AF_INET, SOCK_STREAM, 0);
  require(*fd >= 0, "socket");
  struct sockaddr_in a = {.sin_family = AF_INET,
                          .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  require(!bind(*fd, (struct sockaddr *)&a, sizeof(a)), "bind");
  socklen_t n = sizeof(a);
  require(!getsockname(*fd, (struct sockaddr *)&a, &n), "port");
  return ntohs(a.sin_port);
}
typedef struct {
  char *data;
  size_t bytes;
} buffer;
static size_t collect(char *p, size_t s, size_t n, void *arg) {
  buffer *b = arg;
  if (s && n > SIZE_MAX / s)
    return 0;
  size_t bytes = s * n;
  if (bytes > 32u * 1024u * 1024u - b->bytes)
    return 0;
  char *q = realloc(b->data, b->bytes + bytes + 1);
  if (!q)
    return 0;
  b->data = q;
  memcpy(q + b->bytes, p, bytes);
  b->bytes += bytes;
  q[b->bytes] = 0;
  return bytes;
}
static char *transfer(const char *base, const char *path, const char *method,
                      const char *body, long expected) {
  char url[512];
  snprintf(url, sizeof(url), "%s%s", base, path);
  CURL *curl = curl_easy_init();
  require(curl != NULL, "curl");
  buffer b = {0};
  struct curl_slist *headers =
      curl_slist_append(NULL, "Content-Type: application/json");
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_CUSTOMREQUEST, method);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 10000L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, collect);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &b);
  if (body)
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
  require(curl_easy_perform(curl) == CURLE_OK, "transfer");
  long status = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  if (status != expected)
    fprintf(stderr, "%s %s: %ld %s\n", method, path, status,
            b.data ? b.data : "");
  require(status == expected && b.data, "HTTP status/body");
  return b.data;
}
static json_object *field(json_object *o, const char *name) {
  json_object *v = NULL;
  json_object_object_get_ex(o, name, &v);
  return v;
}
static json_object *json_transfer(const char *base, const char *path,
                                  const char *method, const char *body,
                                  long status) {
  char *text = transfer(base, path, method, body, status);
  json_object *j = json_tokener_parse(text);
  if (!j)
    fprintf(stderr, "Invalid JSON: %s\n", text);
  free(text);
  require(j != NULL, "JSON response");
  return j;
}
static json_object *chat(const char *extra) {
  char body[8192];
  snprintf(body, sizeof(body),
           "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\","
           "\"content\":\"ok\"}]%s}",
           extra);
  json_object *j = json_tokener_parse(body);
  require(j != NULL, "request JSON");
  return j;
}
static void automatic_output_http(const char *api) {
  /* Full names survive JSON escaping; field values never enter the error. */
  char long_name[2049]; memset(long_name,'x',sizeof(long_name)-1);
  long_name[sizeof(long_name)-1]=0;
  const char *names[]={"lie_recovery","a\"b\\c\n","",long_name};
  const char *error_paths[]={"/chat/completions","/responses"};
  for(unsigned a=0;a<2;++a)for(size_t i=0;i<sizeof(names)/sizeof(*names);++i){
    json_object *body=json_object_new_object();
    json_object_object_add(body,"model",json_object_new_string("cpu-test-fixture"));
    json_object_object_add(body,names[i],json_object_new_string("private-value-do-not-echo"));
    json_object *reply=json_transfer(api,error_paths[a],"POST",
      json_object_to_json_string_ext(body,JSON_C_TO_STRING_PLAIN),400);
    json_object *error=field(reply,"error"), *parameter=field(error,"param");
    require(json_object_is_type(parameter,json_type_string) &&
      !strcmp(json_object_get_string(parameter),names[i]),"exact rejected parameter");
    require(!strcmp(json_object_get_string(field(error,"code")),"unsupported_request_field"),"field refusal code");
    require(strstr(json_object_to_json_string(reply),"private-value-do-not-echo")==NULL,"no rejected value disclosure");
    json_object_put(reply);json_object_put(body);
  }
  /* Synthetic non-EOS row proves the omitted budget exceeds the old128 cap. */
  const char *long_requests[] = {
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"LONG\"}]}",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"LONG\",\"store\":false}"};
  const char *paths[] = {"/chat/completions", "/responses"};
  const char *counts[] = {"completion_tokens", "output_tokens"};
  for (unsigned api_index=0;api_index<2;++api_index) {
    json_object *j=json_transfer(api,paths[api_index],"POST",long_requests[api_index],200);
    require(json_object_get_int(field(field(j,"usage"),counts[api_index]))==2044,
            "omitted output limit uses available context past128");
    require(json_object_get_int(api_index ? field(j,"max_output_tokens") :
                               field(field(j,"lie_timings"),"output_token_limit"))==2044,
            "resolved output budget is observable");
    json_object_put(j);
  }
  const char *near_requests[] = {
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"FIXTURE-TOKENS:2045\\n\"}],\"max_completion_tokens\":null,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"FIXTURE-TOKENS:2045\\n\",\"max_output_tokens\":null,\"stream\":true,\"store\":false}"};
  for(unsigned api_index=0;api_index<2;++api_index) {
    char *stream=transfer(api,paths[api_index],"POST",near_requests[api_index],200);
    require(strstr(stream,api_index?"\"max_output_tokens\":3":"\"output_token_limit\":3")!=NULL,
            "null budget uses three remaining tokens");
    require(strstr(stream,api_index?"\"output_tokens\":3":"\"completion_tokens\":3")!=NULL,
            "automatic SSE reports exact output count");
    free(stream);
  }
  json_object *j=json_transfer(api,"/responses","POST",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"ok\",\"max_output_tokens\":null}",200);
  char path[256];snprintf(path,sizeof(path),"/responses/%s",json_object_get_string(field(j,"id")));
  require(json_object_get_int(field(field(j,"usage"),"output_tokens"))==8,
          "auto stored response preserves natural EOS");
  json_object_put(j);
  j=json_transfer(api,path,"GET",NULL,200);
  require(json_object_get_int(field(j,"max_output_tokens"))==2044,
          "stored replay retains resolved output budget");
  json_object_put(j);j=json_transfer(api,path,"DELETE",NULL,200);json_object_put(j);
  j=json_transfer(api,"/chat/completions","POST",
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"FIXTURE-TOKENS:2048\\n\"}]}",400);
  json_object_put(j);
  j=json_transfer(api,"/chat/completions","POST",
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"FIXTURE-TOKENS:2045\\n\"}],\"max_tokens\":4}",400);
  json_object_put(j);
}
/* An EOS-only thought remains a successful text response, never a fabricated
 * answer. Exercise both facades/transports, including a held delimiter prefix.
 */
static void thought_only_http(const char *api, bool optional_chat_tool) {
  const char *prompts[] = {"REASONING-UNCLOSED", "REASONING-PARTIAL"};
  const char *expected[] = {"Unclosed thought 🙂.", "🙂</thi"};
  for (unsigned k = 0; k < 2; ++k)
    for (unsigned responses = 0; responses < (optional_chat_tool ? 1u : 2u); ++responses)
      for (unsigned stream = 0; stream < 2; ++stream) {
        char body[768];
        snprintf(body, sizeof(body),
                 responses
                     ? "{\"model\":\"cpu-test-fixture\",\"input\":\"%s\","
                       "\"reasoning\":{\"effort\":\"medium\"},\"max_output_"
                       "tokens\":128,\"stream\":%s}"
                     : "{\"model\":\"cpu-test-fixture\",\"messages\":[{"
                       "\"role\":\"user\",\"content\":\"%s\"}],\"reasoning_"
                       "effort\":\"medium\",\"max_tokens\":128,\"stream\":%s}",
                 prompts[k], stream ? "true" : "false");
        json_object *request = json_tokener_parse(body);
        if (optional_chat_tool)
          json_object_object_add(request, "tools", json_tokener_parse(
              "[{\"type\":\"function\",\"function\":{\"name\":\"read\","
              "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]"));
        if (stream && !responses) {
          json_object *options = json_object_new_object();
          json_object_object_add(options, "include_usage",
                                 json_object_new_boolean(true));
          json_object_object_add(request, "stream_options", options);
        }
        char *wire = transfer(
            api, responses ? "/responses" : "/chat/completions", "POST",
            json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN),
            200);
        json_object_put(request);
        json_object *final = NULL, *usage = NULL;
        char thought[256] = {0};
        size_t n = 0;
        bool finished = false;
        if (stream) {
          const char *cursor = wire;
          while ((cursor = strstr(cursor, "data: "))) {
            cursor += 6;
            const char *end = strstr(cursor, "\n\n");
            require(end != NULL, "thought-only SSE boundary");
            if (!strncmp(cursor, "[DONE]", 6)) {
              cursor = end + 2;
              continue;
            }
            char *raw = strndup(cursor, (size_t)(end - cursor));
            json_object *event = json_tokener_parse(raw);
            free(raw);
            require(event && !field(event, "error"),
                    "thought-only has no SSE error");
            json_object *piece = NULL;
            if (responses) {
              require(!lie_json_literal(field(event, "type"),
                                        "response.failed"),
                      "no thought-only response error");
              if (lie_json_literal(field(event, "type"),
                                  "response.output_text.delta"))
                require(json_object_get_string_len(field(event, "delta")) == 0,
                        "empty message envelope adds no answer bytes");
              if (lie_json_literal(field(event, "type"),
                                   "response.reasoning_text.delta"))
                piece = field(event, "delta");
              if (lie_json_literal(field(event, "type"),
                                   "response.completed")) {
                final = json_object_get(field(event, "response"));
                finished = true;
              }
            } else {
              json_object *choice =
                  json_object_array_get_idx(field(event, "choices"), 0);
              json_object *delta = field(choice, "delta");
              piece = field(delta, "reasoning_content");
              require(json_object_get_string_len(field(delta, "content")) ==
                              0 &&
                          !field(delta, "tool_calls"),
                      "no invented Chat answer or tool");
              if (lie_json_literal(field(choice, "finish_reason"), "stop"))
                finished = true;
              if (field(event, "usage"))
                usage = json_object_get(field(event, "usage"));
            }
            if (piece) {
              size_t bytes = (size_t)json_object_get_string_len(piece);
              require(bytes < sizeof(thought) - n, "thought-only bound");
              memcpy(thought + n, json_object_get_string(piece), bytes);
              n += bytes;
            }
            json_object_put(event);
            cursor = end + 2;
          }
          require(finished && !strcmp(thought, expected[k]),
                  "complete thought-only stream");
        } else
          final = json_tokener_parse(wire);
        if (final) {
          if (responses) {
            require(lie_json_literal(field(final, "status"), "completed"),
                    "thought-only Responses completed");
            json_object *output = field(final, "output");
            require(
                json_object_array_length(output) == 2,
                "thought-only Responses retains its empty message envelope");
            json_object *item = json_object_array_get_idx(output, 0);
            require(lie_json_literal(field(item, "type"), "reasoning"),
                    "thought-only item kind");
            require(lie_json_literal(field(json_object_array_get_idx(
                                               field(item, "content"), 0),
                                           "text"),
                                     expected[k]),
                    "thought-only saved content");
            json_object *answer = json_object_array_get_idx(output, 1);
            require(
                lie_json_literal(field(answer, "type"), "message") &&
                    json_object_get_string_len(field(
                        json_object_array_get_idx(field(answer, "content"), 0),
                        "text")) == 0,
                "thought-only Responses answer stays empty");
          } else {
            json_object *choice = json_object_array_get_idx(
                            field(final, "choices"), 0),
                        *message = field(choice, "message");
            require(lie_json_literal(field(choice, "finish_reason"), "stop") &&
                        lie_json_literal(field(message, "reasoning_content"),
                                         expected[k]),
                    "thought-only Chat result");
            require(json_object_get_string_len(field(message, "content")) ==
                            0 &&
                        !field(message, "tool_calls"),
                    "empty answer has no callable tool");
          }
          usage = json_object_get(field(final, "usage"));
        }
        require(usage != NULL, "thought-only usage retained");
        json_object *details =
            field(usage, responses ? "output_tokens_details"
                                   : "completion_tokens_details");
        require(json_object_get_int64(field(details, "reasoning_tokens")) ==
                        (int64_t)strlen(expected[k]) &&
                    json_object_get_int64(
                        field(usage, responses ? "output_tokens"
                                               : "completion_tokens")) ==
                        (int64_t)strlen(expected[k]),
                "thought-only physical ledger");
        json_object_put(usage);
        json_object_put(final);
        free(wire);
      }
}
static void reasoning_http(const char *api) {
  const char *expected =
      "Check STOP and <tool_call>bad</tool_call> carefully 🙂.";
  char stored_id[128] = {0};
  for (unsigned responses = 0; responses < 2; ++responses) {
    for (unsigned stream = 0; stream < 2; ++stream) {
      char body[1024];
      snprintf(
          body, sizeof(body),
          responses
              ? "{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING\","
                "\"reasoning\":{\"effort\":\"xhigh\"},\"max_output_tokens\":"
                "128,\"stream\":%s}"
              : "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":"
                "\"user\",\"content\":\"REASONING\"}],\"reasoning_effort\":"
                "\"xhigh\",\"stop\":[\"STOP\",\"Final answer.!\"],\"max_completion_tokens\":128,"
                "\"stream_options\":{\"include_usage\":true},\"stream\":%s}",
          stream ? "true" : "false");
      json_object *request = json_tokener_parse(body);
      if (!responses && !stream)
        json_object_object_del(request, "stream_options");
      char *wire = transfer(
          api, responses ? "/responses" : "/chat/completions", "POST",
          json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN), 200);
      json_object_put(request);
      if (!stream) {
        json_object *response = json_tokener_parse(wire);
        require(response != NULL, "reasoning JSON");
        if (responses) {
          json_object *output = field(response, "output"),
                      *thought = json_object_array_get_idx(output, 0),
                      *answer = json_object_array_get_idx(output, 1);
          require(lie_json_literal(field(thought, "type"), "reasoning") &&
                      json_object_array_length(output) == 2,
                  "reasoning precedes message");
          require(lie_json_literal(field(json_object_array_get_idx(
                                             field(thought, "content"), 0),
                                         "text"),
                                   expected),
                  "Responses thought equality");
          require(lie_json_literal(field(json_object_array_get_idx(
                                             field(answer, "content"), 0),
                                         "text"),
                                   "Final answer."),
                  "Responses final answer equality");
          snprintf(stored_id, sizeof(stored_id), "%s",
                   json_object_get_string(field(response, "id")));
        } else {
          json_object *message =
              field(json_object_array_get_idx(field(response, "choices"), 0),
                    "message");
          require(
              lie_json_literal(field(message, "reasoning_content"), expected),
              "Chat thought equality");
          require(lie_json_literal(field(message, "content"), "Final answer."),
                  "stop string in thought does not stop final answer");
        }
        json_object *usage = field(response, "usage"),
                    *details =
                        field(usage, responses ? "output_tokens_details"
                                               : "completion_tokens_details");
        require(json_object_get_int64(field(details, "reasoning_tokens")) ==
                    (int64_t)strlen(expected) + 8,
                "canonical physical reasoning token count");
        json_object_put(response);
      } else {
        char thought[1024] = {0}, answer[1024] = {0};
        size_t tn = 0, an = 0;
        uint64_t last = 0;
        bool first = true, completed = false;
        const char *cursor = wire;
        while ((cursor = strstr(cursor, "data: "))) {
          cursor += 6;
          const char *end = strstr(cursor, "\n\n");
          require(end != NULL, "reasoning SSE boundary");
          if (!strncmp(cursor, "[DONE]", 6)) {
            cursor = end + 2;
            continue;
          }
          char *raw = strndup(cursor, (size_t)(end - cursor));
          json_object *event = json_tokener_parse(raw);
          free(raw);
          require(event != NULL, "reasoning SSE JSON");
          json_object *delta = NULL;
          if (responses) {
            uint64_t sequence =
                json_object_get_uint64(field(event, "sequence_number"));
            require(first || sequence == last + 1,
                    "reasoning SSE sequence continuity");
            last = sequence;
            first = false;
            if (lie_json_literal(field(event, "type"),
                                 "response.reasoning_text.delta")) {
              require(json_object_get_int(field(event, "output_index")) == 0,
                      "reasoning item index");
              delta = field(event, "delta");
              size_t n = (size_t)json_object_get_string_len(delta);
              require(n < sizeof(thought) - tn, "thought bound");
              memcpy(thought + tn, json_object_get_string(delta), n);
              tn += n;
            } else if (lie_json_literal(field(event, "type"),
                                        "response.output_text.delta")) {
              require(json_object_get_int(field(event, "output_index")) == 1,
                      "answer item follows reasoning");
              delta = field(event, "delta");
              size_t n = (size_t)json_object_get_string_len(delta);
              require(n < sizeof(answer) - an, "answer bound");
              memcpy(answer + an, json_object_get_string(delta), n);
              an += n;
            } else if (lie_json_literal(field(event, "type"),
                                        "response.completed")) {
              completed = true;
              require(json_object_array_length(
                          field(field(event, "response"), "output")) == 2,
                      "completed SSE contains reasoning and answer");
            }
          } else {
            json_object *choice =
                json_object_array_get_idx(field(event, "choices"), 0);
            delta = field(choice, "delta");
            json_object *text = field(delta, "reasoning_content");
            if (text) {
              size_t n = (size_t)json_object_get_string_len(text);
              require(n < sizeof(thought) - tn, "Chat thought bound");
              memcpy(thought + tn, json_object_get_string(text), n);
              tn += n;
            }
            text = field(delta, "content");
            if (text) {
              size_t n = (size_t)json_object_get_string_len(text);
              require(n < sizeof(answer) - an, "Chat answer bound");
              memcpy(answer + an, json_object_get_string(text), n);
              an += n;
            }
          }
          json_object_put(event);
          cursor = end + 2;
        }
        require(!strcmp(thought, expected) && !strcmp(answer, "Final answer."),
                "SSE reasoning/content equality");
        require(!responses || completed, "Responses reasoning completion");
      }
      free(wire);
    }
  }
  char path[256];
  snprintf(path, sizeof(path), "/responses/%s", stored_id);
  json_object *saved = json_transfer(api, path, "GET", NULL, 200);
  require(
      lie_json_literal(
          field(json_object_array_get_idx(field(saved, "output"), 0), "type"),
          "reasoning"),
      "retrieved reasoning item");
  json_object_put(saved);
  char replay[300];
  snprintf(replay, sizeof(replay), "%s?stream=true", path);
  char *events = transfer(api, replay, "GET", NULL, 200);
  require(strstr(events, "response.reasoning_text.delta") &&
              strstr(events, "response.reasoning_text.done"),
          "retained reasoning replay");
  free(events);
  char follow[1024];
  snprintf(follow, sizeof(follow),
           "{\"model\":\"cpu-test-fixture\",\"previous_response_id\":\"%s\","
           "\"input\":\"REASONING\",\"reasoning\":{\"effort\":\"high\"},\"max_"
           "output_tokens\":128,\"store\":false}",
           stored_id);
  saved = json_transfer(api, "/responses", "POST", follow, 200);
  json_object_put(saved);
  saved = json_transfer(api, path, "DELETE", NULL, 200);
  json_object_put(saved);
  /* A length stop while thinking produces an incomplete reasoning item, with
   * an empty final answer and no fabricated tool call. */
  saved = json_transfer(
      api, "/responses", "POST",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING\",\"reasoning\":{"
      "\"effort\":\"xhigh\"},\"max_output_tokens\":4,\"store\":false}",
      200);
  require(lie_json_literal(field(saved, "status"), "incomplete") &&
              lie_json_literal(
                  field(json_object_array_get_idx(field(saved, "output"), 0),
                        "status"),
                  "incomplete"),
          "reasoning truncation remains incomplete");
  json_object_put(saved);
  /* Reasoning stays out of answer logprobs, including saved Responses. */
  saved = json_transfer(
      api, "/responses", "POST",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING\",\"reasoning\":{"
      "\"effort\":\"xhigh\"},\"top_logprobs\":2,\"max_output_tokens\":128}",
      200);
  snprintf(path, sizeof(path), "/responses/%s",
           json_object_get_string(field(saved, "id")));
  for (unsigned stored = 0; stored < 2; ++stored) {
    if (stored) {
      json_object_put(saved);
      saved = json_transfer(api, path, "GET", NULL, 200);
    }
    json_object *output = field(saved, "output");
    json_object *thought = json_object_array_get_idx(
        field(json_object_array_get_idx(output, 0), "content"), 0);
    json_object *answer = json_object_array_get_idx(
        field(json_object_array_get_idx(output, 1), "content"), 0);
    require(!field(thought, "logprobs"), "reasoning has no answer logprobs");
    require(json_object_array_length(field(answer, "logprobs")) ==
                strlen("Final answer."),
            "answer-only logprobs");
  }
  json_object_put(saved);
  saved = json_transfer(api, path, "DELETE", NULL, 200);
  json_object_put(saved);
  saved =
      json_transfer(api, "/chat/completions", "POST",
                    "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":"
                    "\"user\",\"content\":\"REASONING\"}],\"reasoning_effort\":"
                    "\"xhigh\",\"max_tokens\":128,\"n\":2}",
                    200);
  require(json_object_array_length(field(saved, "choices")) == 2,
          "two reasoning choices");
  for (unsigned i = 0; i < 2; ++i) {
    json_object *message =
        field(json_object_array_get_idx(field(saved, "choices"), i), "message");
    require(lie_json_literal(field(message, "reasoning_content"), expected) &&
                lie_json_literal(field(message, "content"), "Final answer."),
            "per-choice reasoning is independent");
  }
  require(json_object_get_int64(
              field(field(field(saved, "usage"), "completion_tokens_details"),
                    "reasoning_tokens")) == 2 * ((int64_t)strlen(expected) + 8),
          "choices reasoning usage aggregates physical counts");
  json_object_put(saved);
  for (unsigned responses = 0; responses < 2; ++responses) {
    char body[2048];
    snprintf(
        body, sizeof(body),
        responses
            ? "{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING-TOOL\","
              "\"reasoning\":{\"effort\":\"xhigh\"},\"max_output_tokens\":512,"
              "\"store\":false,\"tools\":[{\"type\":\"function\",\"name\":"
              "\"read\",\"parameters\":{\"type\":\"object\",\"properties\":{"
              "\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}]}"
            : "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":"
              "\"user\",\"content\":\"REASONING-TOOL\"}],\"reasoning_effort\":"
              "\"xhigh\",\"max_tokens\":512,\"tools\":[{\"type\":\"function\","
              "\"function\":{\"name\":\"read\",\"parameters\":{\"type\":"
              "\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
              "\"required\":[\"path\"]}}}]}");
    saved = json_transfer(api, responses ? "/responses" : "/chat/completions",
                          "POST", body, 200);
    if (responses) {
      json_object *output = field(saved, "output");
      require(json_object_array_length(output) == 2,
              "reasoning then one callable function");
      require(
          lie_json_literal(field(json_object_array_get_idx(output, 0), "type"),
                           "reasoning"),
          "tool turn preserves reasoning item");
      require(lie_json_literal(
                  field(json_object_array_get_idx(output, 1), "name"), "read"),
              "only validated answer tool is callable");
    } else {
      json_object *message = field(
          json_object_array_get_idx(field(saved, "choices"), 0), "message");
      require(field(message, "reasoning_content") &&
                  json_object_array_length(field(message, "tool_calls")) == 1,
              "reasoning tool frame never creates a call");
    }
    json_object_put(saved);
  }
}
static void budget_http(const char *api, const char *management) {
  json_object *before = json_transfer(management, "/actuator/llm", "GET", NULL, 200);
  int64_t start = json_object_get_int64(field(field(before, "scheduler"), "forced_reasoning_tokens"));
  json_object_put(before);
  for (unsigned responses = 0; responses < 2; ++responses) {
    const char *path = responses ? "/responses" : "/chat/completions";
    const char *base = responses
        ? "{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING\",\"reasoning\":{\"effort\":\"high\"},\"max_output_tokens\":128}"
        : "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"REASONING\"}],\"reasoning_effort\":\"high\",\"max_tokens\":128}";
    json_object *body = json_tokener_parse(base);
    json_object_object_add(body, "reasoning_budget", json_object_new_int(12));
    for (unsigned stream = 0; stream < 2; ++stream) {
      json_object_object_add(body, "stream", json_object_new_boolean(stream));
      char *wire = transfer(api, path, "POST", json_object_to_json_string(body), 200);
      char text[256] = {0}; size_t bytes = 0;
      if (!stream) {
        json_object *j = json_tokener_parse(wire), *usage = field(j, "usage");
        require(json_object_get_int64(field(field(usage, responses ? "output_tokens_details" : "completion_tokens_details"), "reasoning_tokens")) == 12,
                "forced close tokens counted in physical reasoning usage");
        const char *answer = responses
            ? json_object_get_string(field(json_object_array_get_idx(field(json_object_array_get_idx(field(j, "output"), 1), "content"), 0), "text"))
            : json_object_get_string(field(field(json_object_array_get_idx(field(j, "choices"), 0), "message"), "content"));
        require(answer && !strcmp(answer, "Budget answer."), "budget leaves answer phase");
        json_object_put(j);
      } else {
        const char *p = wire;
        while ((p = strstr(p, "data: "))) {
          p += 6; const char *end = strstr(p, "\n\n");
          require(end != NULL, "budget SSE boundary");
          char *line = strndup(p, (size_t)(end - p));
          json_object *j = json_tokener_parse(line); free(line);
          if (j) {
            json_object *part = NULL;
            if (responses && lie_json_literal(field(j, "type"), "response.output_text.delta"))
              part = field(j, "delta");
            else if (!responses && json_object_array_length(field(j, "choices")))
              part = field(field(json_object_array_get_idx(field(j, "choices"), 0), "delta"), "content");
            if (part) {
              size_t n = (size_t)json_object_get_string_len(part);
              require(n < sizeof(text) - bytes, "bounded SSE text");
              memcpy(text + bytes, json_object_get_string(part), n); bytes += n;
            }
            json_object_put(j);
          }
          p = end + 2;
        }
        require(!strcmp(text, "Budget answer."), "SSE budget answer parity");
      }
      free(wire);
    }
    json_object_object_add(body, "stream", json_object_new_boolean(false));
    const char *invalid[] = {"null", "-1", "1.5", "true", "\"12\"", "1048577", "7", "128"};
    for (unsigned i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
      json_object_object_add(body, "reasoning_budget", json_tokener_parse(invalid[i]));
      free(transfer(api, path, "POST", json_object_to_json_string(body), 400));
    }
    json_object_put(body);
  }
  json_object *after = json_transfer(management, "/actuator/llm", "GET", NULL, 200);
  int64_t finish = json_object_get_int64(field(field(after, "scheduler"), "forced_reasoning_tokens"));
  require(finish - start == 32, "core API counts four completed real fixture closes");
  json_object_put(after);
  /* The periodic publisher uses the same ledger; allow one service tick. */
  char expected[128]; snprintf(expected, sizeof(expected), "llm_tokens_reasoning_forced_total %lld", (long long)finish);
  bool seen = false;
  for (unsigned i = 0; i < 200 && !seen; ++i) {
    char *metrics = transfer(management, "/actuator/prometheus", "GET", NULL, 200);
    seen = strstr(metrics, expected) != NULL; free(metrics);
    if (!seen) pause_ms();
  }
  require(seen, "Prometheus and API share forced token ledger");
}
static void loop_http(const char *api,const char *management,bool stop,bool close_reasoning){
  json_object *before=json_transfer(management,"/actuator/llm","GET",NULL,200);
  uint64_t prior=json_object_get_uint64(field(field(before,"token_loops"),"episodes"));
  json_object_put(before);
  for(unsigned reasoning=0;reasoning<2;++reasoning){
    char body[512];snprintf(body,sizeof(body),
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"TOKEN-LOOP\"}],\"reasoning_effort\":\"%s\",\"max_tokens\":320}",reasoning?"medium":"none");
    json_object *response=json_transfer(api,"/chat/completions","POST",body,stop?503:200);
    if(stop)require(lie_json_literal(field(field(response,"error"),"message"),"generation_loop_detected"),"loop stop has an explicit cancellation cause");
    else if(close_reasoning && reasoning) {
      json_object *choice=json_object_array_get_idx(field(response,"choices"),0);
      require(lie_json_literal(field(choice,"finish_reason"),"stop") &&
              lie_json_literal(field(field(choice,"message"),"content"),"Budget answer."),
              "thinking loop closes and the same chat job delivers its visible answer");
    } else require(json_object_get_uint64(field(field(response,"usage"),"completion_tokens"))==256,"observed loop preserves generated output");
    json_object_put(response);
  }
  json_object *after=json_transfer(management,"/actuator/llm","GET",NULL,200);
  json_object *loops=field(after,"token_loops"),*last=field(loops,"last");
  require(json_object_get_uint64(field(loops,"episodes"))==prior+2,"one loop episode per repeated run");
  require(json_object_get_int(field(last,"period_tokens"))==4&&json_object_get_int(field(last,"detected_at"))==128,"physical period and exact first detection frontier");
  require(lie_json_literal(field(last,"phase"),"reasoning")&&json_object_get_boolean(field(last,"stopped"))==stop,"core loop phase and stop action");
  require(json_object_get_boolean(field(last,"job_retired"))&&
    !json_object_get_boolean(field(last,"live_active_suffix")),"retired loop is explicitly historical");
  require(json_object_get_int(field(field(loops,"policy"),"max_period"))==256,"reported detector policy");
  if(close_reasoning) {
    require(lie_json_literal(field(field(loops,"policy"),"mode"),"close-reasoning") &&
            json_object_get_uint64(field(field(after,"scheduler"),"forced_reasoning_tokens"))==strlen("</think>"),
            "only the thinking job used the model's forced close");
  }
  char expected[128];snprintf(expected,sizeof(expected),"llm_loop_episodes_total %llu\n",(unsigned long long)(prior+2));
  char *prom=transfer(management,"/actuator/prometheus","GET",NULL,200);
  require(strstr(prom,expected)!=NULL&&strstr(prom,"llm_loop_last_period 4\n"),"Prometheus and API share loop observations");
  free(prom);json_object_put(after);
}
static void completion_http(const char *api,const char *management){
  json_object *before=json_transfer(management,"/actuator/llm","GET",NULL,200);
  uint64_t prior=json_object_get_uint64(field(field(before,"completions"),"empty_closed"));
  json_object_put(before);
  json_object *reply=json_transfer(api,"/chat/completions","POST",
    "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"REASONING-CLOSED-EMPTY\"}],\"reasoning_effort\":\"medium\",\"max_tokens\":128}",200);
  json_object_put(reply);
  json_object *after=json_transfer(management,"/actuator/llm","GET",NULL,200);
  json_object *i=field(after,"completions"),*last=field(i,"last");
  require(json_object_get_uint64(field(i,"empty_closed"))==prior+1,"closed empty answer counted separately");
  require(json_object_get_boolean(field(last,"close_seen"))&&!json_object_get_boolean(field(last,"reasoning_open"))&&
    !json_object_get_boolean(field(last,"has_answer")),"close marker observed without answer");
  require(json_object_get_int(field(last,"terminal_token"))==2047,"selected fixture terminal ID");
  json_object *diagnostic=field(after,"diagnostics"),*shapes=field(diagnostic,"prefill_shapes");
  uint64_t full=json_object_get_uint64(field(field(shapes,"full_chunk"),"tokens"));
  uint64_t tail=json_object_get_uint64(field(field(shapes,"remainder"),"tokens"));
  require(json_object_get_boolean(field(diagnostic,"enabled"))&&full+tail==
    json_object_get_uint64(field(field(diagnostic,"prefill"),"tokens")),"prefill shape API partitions the enabled ledger");
  char expected[160];snprintf(expected,sizeof(expected),"llm_completion_observations_total{kind=\"empty_closed\"} %llu\n",(unsigned long long)(prior+1));
  char *prom=transfer(management,"/actuator/prometheus","GET",NULL,200);
  require(strstr(prom,expected)!=NULL,"Prometheus and completion API share counters");
  snprintf(expected,sizeof(expected),"llm_diagnostic_prefill_shape_tokens_total{shape=\"remainder\"} %llu\n",(unsigned long long)tail);
  require(strstr(prom,expected)!=NULL,"Prometheus and prefill shape API share token counts");
  free(prom);json_object_put(after);
}
static void whitespace_http(const char *api,const char *management){
  json_object *before=json_transfer(management,"/actuator/llm","GET",NULL,200);
  uint64_t prior=json_object_get_uint64(field(field(before,"completions"),"whitespace_only"));
  json_object_put(before);
  for(unsigned responses=0;responses<2;++responses){
    json_object *reply=json_transfer(api,responses?"/responses":"/chat/completions","POST",
      responses?"{\"model\":\"cpu-test-fixture\",\"input\":\"REASONING-WHITESPACE\",\"reasoning\":{\"effort\":\"medium\"},\"max_output_tokens\":128}":
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"REASONING-WHITESPACE\"}],\"reasoning_effort\":\"medium\",\"max_tokens\":128}",200);
    json_object_put(reply);
    json_object *after=json_transfer(management,"/actuator/llm","GET",NULL,200);
    json_object *i=field(after,"completions"),*last=field(i,"last");
    require(json_object_get_uint64(field(i,"whitespace_only"))==prior+responses+1,"whitespace-only answer counter");
    require(json_object_get_boolean(field(last,"has_answer"))&&
      json_object_get_boolean(field(last,"answer_whitespace_only"))&&
      json_object_get_boolean(field(last,"close_seen")),"separate byte presence and whitespace content");
    char expected[160];snprintf(expected,sizeof(expected),"llm_completion_observations_total{kind=\"whitespace_only\"} %llu\n",(unsigned long long)(prior+responses+1));
    char *prom=transfer(management,"/actuator/prometheus","GET",NULL,200);
    require(strstr(prom,expected)!=NULL,"whitespace API and Prometheus share the core counter");
    free(prom);json_object_put(after);
  }
}
static void request_witness_http(const char *api){
  const char *body="{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"REASONING-WHITESPACE\"}],\"reasoning_effort\":\"medium\",\"max_tokens\":128}";
  json_object *reply=json_transfer(api,"/chat/completions","POST",body,200);
  const char *id=json_object_get_string(field(reply,"id"));
  char path[4400];snprintf(path,sizeof(path),"%s/%s.0.witness.json",witness_directory,id);
  json_object *witness=NULL;
  for(unsigned i=0;i<500&&!witness;++i){
    if(!access(path,R_OK))witness=json_object_from_file(path);
    if(!witness)pause_ms();
  }
  require(witness&&json_object_get_boolean(field(witness,"retired"))&&
    json_object_get_boolean(field(witness,"physical_ids_complete")),"retired physical request witness");
  require(json_object_get_uint64(field(witness,"output_tokens"))==
    json_object_get_uint64(field(field(reply,"usage"),"completion_tokens")),"witness and API physical usage");
  require(json_object_get_int(field(witness,"terminal_token"))==2047,"witness terminal observation");
  snprintf(path,sizeof(path),"%s/%s.request.json",witness_directory,id);
  struct stat st;require(!stat(path,&st)&&(st.st_mode&0777)==0600,"private witness file");
  FILE *f=fopen(path,"r");char saved[1024];require(f!=NULL,"raw request");
  size_t n=fread(saved,1,sizeof(saved)-1,f);saved[n]=0;require(fclose(f)==0&&!strcmp(saved,body),"exact HTTP request bytes");
  snprintf(path,sizeof(path),"%s/%s.0.prompt.json",witness_directory,id);
  json_object *ids=json_object_from_file(path);
  require(ids&&json_object_is_type(ids,json_type_array)&&json_object_array_length(ids)==4,"complete physical prompt");json_object_put(ids);
  snprintf(path,sizeof(path),"%s/%s.0.output.json",witness_directory,id);ids=json_object_from_file(path);
  require(ids&&json_object_is_type(ids,json_type_array)&&json_object_array_length(ids)==
    json_object_get_uint64(field(witness,"output_tokens")),"complete physical output excluding EOS");
  json_object_put(ids);json_object_put(witness);json_object_put(reply);
}
static size_t abandon_collect(char *p, size_t s, size_t n, void *arg) {
  size_t bytes = collect(p, s, n, arg);
  buffer *b = arg;
  return bytes && strstr(b->data, "event: response.output_text.delta") ? 0
                                                                       : bytes;
}
static size_t slow_foreground_collect(char *p, size_t s, size_t n, void *arg) {
  size_t bytes = collect(p, s, n, arg);
  if (!bytes)
    return 0;
  struct timespec delay = {0, 100000000};
  nanosleep(&delay, NULL);
  buffer *body = arg;
  return strstr(body->data, "event: response.output_text.delta") ? 0 : bytes;
}
static void slow_foreground_disconnect(const char *api,
                                       const char *management) {
  json_object *before = json_transfer(management, "/actuator/llm", "GET",
                                      NULL, 200);
  uint64_t cancelled = json_object_get_uint64(
      field(field(before, "scheduler"), "cancelled"));
  json_object_put(before);
  char url[512];
  snprintf(url, sizeof(url), "%s/responses", api);
  CURL *curl = curl_easy_init();
  require(curl != NULL, "slow foreground curl");
  struct curl_slist *headers =
      curl_slist_append(NULL, "Content-Type: application/json");
  buffer body = {0};
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS,
                   "{\"model\":\"cpu-test-fixture\",\"input\":\"SLOW-DECODE\","
                   "\"max_output_tokens\":128,\"stream\":true}");
  curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 10000L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, slow_foreground_collect);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
  require(curl_easy_perform(curl) == CURLE_WRITE_ERROR && body.data &&
              strstr(body.data, "event: response.output_text.delta"),
          "slow foreground stream interrupted after output");
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  free(body.data);
  bool retired = false;
  for (unsigned i = 0; i < 500; ++i) {
    json_object *state = json_transfer(management, "/actuator/llm", "GET",
                                       NULL, 200);
    json_object *scheduler = field(state, "scheduler");
    retired = json_object_get_uint64(field(scheduler, "cancelled")) ==
                  cancelled + 1 &&
              !json_object_get_int(field(scheduler, "active"));
    json_object_put(state);
    if (retired)
      break;
    pause_ms();
  }
  require(retired, "slow foreground request cancelled and retired");
  json_object *fresh = json_transfer(
      api, "/responses", "POST",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"normal\","
      "\"max_output_tokens\":2}", 200);
  json_object_put(fresh);
}
static char *abandon_background_stream(const char *base) {
  char url[512];
  snprintf(url, sizeof(url), "%s/responses", base);
  CURL *curl = curl_easy_init();
  require(curl != NULL, "abort curl");
  struct curl_slist *headers =
      curl_slist_append(NULL, "Content-Type: application/json");
  buffer b = {0};
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(
      curl, CURLOPT_POSTFIELDS,
      "{\"model\":\"cpu-test-fixture\",\"input\":\"SLOW-DECODE\",\"max_output_"
      "tokens\":12,\"background\":true,\"stream\":true}");
  curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 10000L);
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, abandon_collect);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &b);
  require(curl_easy_perform(curl) == CURLE_WRITE_ERROR,
          "intentional creating stream disconnect");
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  const char *data = b.data ? strstr(b.data, "data: ") : NULL;
  require(data != NULL, "abandoned first event");
  const char *p = data + 6, *end = strstr(p, "\n\n");
  require(end != NULL, "abandoned event boundary");
  char *raw = strndup(p, (size_t)(end - p));
  json_object *j = json_tokener_parse(raw);
  free(raw);
  require(j != NULL, "abandoned event JSON");
  const char *identity =
      json_object_get_string(field(field(j, "response"), "id"));
  require(identity != NULL, "abandoned event identity");
  char *id = strdup(identity);
  json_object_put(j);
  free(b.data);
  require(id != NULL, "abandoned response id");
  return id;
}
static void stream_choices(const char *text) {
  unsigned finishes = 0, usage = 0, done = 0;
  bool indexes[3] = {0};
  const char *p = text;
  while ((p = strstr(p, "data: "))) {
    p += 6;
    const char *end = strstr(p, "\n\n");
    require(end != NULL, "SSE boundary");
    if ((size_t)(end - p) == 6 && !memcmp(p, "[DONE]", 6)) {
      ++done;
      p = end + 2;
      continue;
    }
    char *raw = strndup(p, (size_t)(end - p));
    json_object *j = json_tokener_parse(raw);
    free(raw);
    require(j != NULL, "SSE JSON");
    json_object *choices = field(j, "choices");
    if (!json_object_array_length(choices))
      ++usage;
    else {
      json_object *c = json_object_array_get_idx(choices, 0);
      int index = json_object_get_int(field(c, "index"));
      require(index >= 0 && index < 3, "SSE choice index");
      indexes[index] = true;
      if (field(c, "finish_reason"))
        ++finishes;
    }
    json_object_put(j);
    p = end + 2;
  }
  require(finishes == 3 && usage == 1 && done == 1 && indexes[0] &&
              indexes[1] && indexes[2],
          "complete multi-choice SSE");
}
static void sampling_filters_http(const char *api) {
  const char *paths[] = {"/chat/completions", "/responses"};
  const char *prefixes[] = {
      "{\"model\":\"cpu-test-fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":16",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"ok\",\"max_output_tokens\":16"
  };
  const char *bad[] = {",\"top_k\":-1", ",\"top_k\":2147483648",
                      ",\"top_k\":18446744073709551615", ",\"top_k\":1.0",
                      ",\"top_k\":true", ",\"top_k\":null",
                      ",\"min_p\":-0.01", ",\"min_p\":1.01",
                      ",\"min_p\":true", ",\"min_p\":null",
                      ",\"seed\":-1", ",\"seed\":1.0", ",\"seed\":true",
                      ",\"seed\":9223372036854775808",
                      ",\"frequency_penalty\":2.01", ",\"presence_penalty\":-2.01",
                      ",\"top_p\":-1e-50", ",\"top_p\":1.0000000001",
                      ",\"temperature\":2.0000000001"};
  for (size_t endpoint = 0; endpoint < 2; ++endpoint) {
    char body[1024];
    snprintf(body, sizeof(body), "%s,\"top_k\":5,\"min_p\":0.05,\"seed\":123,"
             "\"frequency_penalty\":-1,\"presence_penalty\":1.5}", prefixes[endpoint]);
    json_object *j = json_transfer(api, paths[endpoint], "POST", body, 200);
    if (endpoint == 1) {
      require(json_object_get_int(field(j, "top_k")) == 5 &&
                  json_object_get_double(field(j, "min_p")) == .05 &&
                  json_object_is_type(field(j, "seed"),json_type_int) &&
                  json_object_get_int64(field(j, "seed")) == 123 &&
                  json_object_get_double(field(j, "frequency_penalty")) == -1 &&
                  json_object_get_double(field(j, "presence_penalty")) == 1.5,
              "response sampling controls echo");
      char retained[256];
      snprintf(retained, sizeof(retained), "/responses/%s", json_object_get_string(field(j, "id")));
      json_object *stored = json_transfer(api, retained, "GET", NULL, 200);
      require(json_object_get_int(field(stored, "top_k")) == 5 &&
                  json_object_get_double(field(stored, "min_p")) == .05 &&
                  json_object_is_type(field(stored, "seed"),json_type_int) &&
                  json_object_get_int64(field(stored, "seed")) == 123 &&
                  json_object_get_double(field(stored, "frequency_penalty")) == -1 &&
                  json_object_get_double(field(stored, "presence_penalty")) == 1.5,
              "stored response sampling controls");
      json_object_put(stored);
      stored = json_transfer(api, retained, "DELETE", NULL, 200);
      json_object_put(stored);
    }
    json_object_put(j);
    snprintf(body, sizeof(body), "%s,\"store\":false,\"temperature\":null,\"top_p\":null,"
             "\"seed\":null,\"frequency_penalty\":null,\"presence_penalty\":null}", prefixes[endpoint]);
    j = json_transfer(api, paths[endpoint], "POST", body, 200);
    json_object_put(j);
    snprintf(body, sizeof(body), "%s,\"store\":false,\"top_p\":0}", prefixes[endpoint]);
    j = json_transfer(api, paths[endpoint], "POST", body, 200);
    json_object_put(j);
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i) {
      snprintf(body, sizeof(body), "%s%s}", prefixes[endpoint], bad[i]);
      j = json_transfer(api, paths[endpoint], "POST", body, 400);
      require(field(j, "error") != NULL, "invalid filter error object");
      const char *start=bad[i]+2, *end=strchr(start,'"');
      const char *parameter=json_object_get_string(field(field(j,"error"),"param"));
      require(end && parameter && strlen(parameter)==(size_t)(end-start) &&
                  !memcmp(parameter,start,(size_t)(end-start)),
              "invalid sampling error identifies parameter");
      json_object_put(j);
    }
  }
}
static uint64_t response_sequences(const char *text, int64_t after) {
  const char *p = text;
  uint64_t last = 0;
  bool any = false, terminal = false;
  while ((p = strstr(p, "data: "))) {
    p += 6;
    const char *end = strstr(p, "\n\n");
    require(end != NULL, "response frame");
    char *raw = strndup(p, (size_t)(end - p));
    json_object *j = json_tokener_parse(raw);
    free(raw);
    require(j != NULL, "response event JSON");
    int64_t sequence = json_object_get_int64(field(j, "sequence_number"));
    require(sequence > after && (!any || sequence == (int64_t)last + 1),
            "resume sequence monotonic/contiguous");
    if (!any)
      require(sequence == after + 1, "resume first event");
    any = true;
    last = (uint64_t)sequence;
    if (lie_json_literal(field(j, "type"), "response.completed") ||
        lie_json_literal(field(j, "type"), "response.incomplete"))
      terminal = true;
    json_object_put(j);
    p = end + 2;
  }
  require(any && terminal && !strstr(text, "[DONE]"),
          "response replay terminal");
  return last;
}
int main(int argc, char **argv) {
  bool loop_stop=argc==3&&!strcmp(argv[2],"loop-stop");
  bool loop_close=argc==3&&!strcmp(argv[2],"loop-close");
  bool mtp=argc==3&&!strcmp(argv[2],"mtp13");
  bool sampling_defaults=argc==3&&!strcmp(argv[2],"sampling-defaults");
  require(argc==2 || mtp || loop_stop || loop_close || sampling_defaults,
          "server path and optional mtp13, loop-stop, loop-close or sampling-defaults");
  atexit(cleanup);
  require(getcwd(witness_directory,sizeof(witness_directory)-32)!=NULL,"witness base directory");
  strcat(witness_directory,"/request-witness-XXXXXX");
  require(mkdtemp(witness_directory)!=NULL,"private witness directory");
  int a, b;
  unsigned ap = reserve(&a), mp = reserve(&b);
  char api[128], health[128], aps[16], mps[16];
  snprintf(api, sizeof(api), "http://127.0.0.1:%u/v1", ap);
  snprintf(health, sizeof(health),
           "http://127.0.0.1:%u/actuator/health/readiness", mp);
  snprintf(aps, sizeof(aps), "%u", ap);
  snprintf(mps, sizeof(mps), "%u", mp);
  close(a);
  close(b);
  owned = fork();
  require(owned >= 0, "fork");
  if (!owned) {
    setenv("PATH", "/nonexistent-native-openai-test", 1);
    if (sampling_defaults) {
      execl(argv[1], argv[1], "--model", ":fixture:", "--model-id", "cpu-test-fixture",
            "--host", "127.0.0.1", "--port", aps, "--management-port", mps,
            "--context", "2048", "--temperature", "1", "--top-k", "20", "--top-p", "0.95", (char *)NULL);
      _exit(127);
    }
    if (mtp) {
      execl(argv[1], argv[1], "--model", ":embedded-mtp-fixture:", "--mtp",
            "--model-id", "cpu-test-fixture", "--host",
            "127.0.0.1", "--port", aps, "--management-port", mps, "--context",
            "2048", "--prefill-chunk", "16", "--max-active", "8",
            "--kv-cache-ram-mb", "0", "--diagnostics", "--debug-request-dir",witness_directory,(char *)NULL);
      _exit(127);
    }
    execl(argv[1], argv[1], "--model", ":fixture:", "--model-id",
          "cpu-test-fixture", "--host", "127.0.0.1", "--port", aps,
          "--management-port", mps, "--context", "2048", "--prefill-chunk",
          "16", "--max-active", "8", "--kv-cache-ram-mb", "0",
          "--loop-detection",loop_stop?"stop":loop_close?"close-reasoning":"report","--debug-loops","--debug-completions","--diagnostics","--debug-request-dir",witness_directory,(char *)NULL);
    _exit(127);
  }
  bool ready = false;
  for (unsigned i = 0; i < 500; ++i) {
    nb_error error = {0};
    json_object *j = nb_http_get(health, .1, &error);
    if (j) {
      json_object_put(j);
      ready = true;
      break;
    }
    pause_ms();
  }
  require(ready, "readiness");
  char management[128];
  snprintf(management, sizeof(management), "http://127.0.0.1:%u", mp);
  json_object *scheduler_status=json_transfer(management,"/actuator/llm","GET",NULL,200);
  const char *scheduler_policy = json_object_get_string(
      field(field(scheduler_status,"scheduler"),"policy"));
  require(scheduler_policy && !strcmp(scheduler_policy,"cold-exclusive"),
          "server selects exclusive cold prefill");
  json_object_put(scheduler_status);
  if (sampling_defaults) {
    json_object *status=json_transfer(management,"/actuator/llm","GET",NULL,200);
    json_object *defaults=field(field(status,"backend"),"sampling_defaults");
    require(defaults && json_object_get_double(field(defaults,"temperature"))==1 &&
            json_object_get_int(field(defaults,"top_k"))==20 &&
            json_object_get_double(field(defaults,"top_p"))==.95,"resolved core sampling defaults");
    json_object_put(status);
    const char *extra[]={",\"max_tokens\":4",",\"max_tokens\":4,\"temperature\":null,\"top_p\":null",
                         ",\"max_tokens\":4,\"temperature\":0,\"top_k\":0,\"top_p\":1"};
    for(unsigned i=0;i<3;++i) {
      json_object *body=chat(extra[i]);
      json_object *reply=json_transfer(api,"/chat/completions","POST",json_object_to_json_string(body),200);
      require(field(reply,"choices")!=NULL,"configured sampling HTTP completion");
      json_object_put(reply);json_object_put(body);
    }
    cleanup();puts("PASS: configured core sampling defaults and explicit request controls (CPU fixture).");return 0;
  }
  loop_http(api,management,loop_stop,loop_close);
  if(loop_close){cleanup();puts("PASS: a reasoning loop continues into a visible answer (CPU fixture).");return 0;}
  if(loop_stop){cleanup();puts("PASS: explicit token loop cancellation and shared metrics (CPU fixture).");return 0;}
  completion_http(api,management);
  whitespace_http(api,management);
  request_witness_http(api);
  budget_http(api, management);
  reasoning_http(api);
  thought_only_http(api, false);
  thought_only_http(api, true);
  automatic_output_http(api);
  sampling_filters_http(api);
  json_object *j =
      json_transfer(api, "/models/cpu-test-fixture", "GET", NULL, 200);
  require(lie_json_literal(field(j, "object"), "model"), "model detail");
  require(json_object_get_int(field(j, "context_length")) == 2048 &&
              json_object_get_int(field(j, "max_output_tokens")) ==
                  LIE_CORE_DEFAULT_OUTPUT,
          "model detail advertises actual context and output ceiling");
  json_object_put(j);
  j=json_transfer(api,"/models","GET",NULL,200);
  json_object *listed=json_object_array_get_idx(field(j,"data"),0);
  require(json_object_get_int(field(listed, "context_length")) == 2048 &&
              json_object_get_int(field(listed, "max_output_tokens")) ==
                  LIE_CORE_DEFAULT_OUTPUT,
          "model list supports automatic client discovery");
  json_object_put(j);
  char *abandoned_id = abandon_background_stream(api), abandoned_path[256];
  snprintf(abandoned_path, sizeof(abandoned_path), "/responses/%s?stream=true",
           abandoned_id);
  char *abandoned_stream = transfer(api, abandoned_path, "GET", NULL, 200);
  response_sequences(abandoned_stream, -1);
  free(abandoned_stream);
  snprintf(abandoned_path, sizeof(abandoned_path), "/responses/%s",
           abandoned_id);
  j = json_transfer(api, abandoned_path, "GET", NULL, 200);
  require(json_object_get_int(field(field(j, "usage"), "output_tokens")) == 12,
          "background owns credits after creating disconnect");
  json_object_put(j);
  free(abandoned_id);
  slow_foreground_disconnect(api, management);
  json_object *r = chat(",\"stop\":\"🙂\"");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  json_object *message =
      field(json_object_array_get_idx(field(j, "choices"), 0), "message");
  require(
      !strcmp(json_object_get_string(field(message, "content")), "fixture: "),
      "stop spans tokens");
  json_object_put(j);
  json_object_put(r);
  r = chat(",\"stop\":\"🙂\",\"logprobs\":true");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  require(
      json_object_array_length(field(
          field(json_object_array_get_idx(field(j, "choices"), 0), "logprobs"),
          "content")) == 2,
      "stopped token logprobs hidden");
  json_object_put(j);
  json_object_put(r);
  r = chat(",\"n\":3,\"logprobs\":true,\"top_logprobs\":2,\"store\":true,"
           "\"metadata\":{\"task\":\"multi\"},\"service_tier\":\"auto\"");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  require(json_object_array_length(field(j, "choices")) == 3, "three choices");
  require(lie_json_literal(field(j, "service_tier"), "default"),
          "actual local service tier");
  require(json_object_get_int(field(field(j, "usage"), "completion_tokens")) ==
              24,
          "aggregate usage");
  for (unsigned i = 0; i < 3; ++i) {
    json_object *c = json_object_array_get_idx(field(j, "choices"), i),
                *logs = field(field(c, "logprobs"), "content");
    require(json_object_get_int(field(c, "index")) == (int)i &&
                json_object_array_length(logs) == 8,
            "choice logprobs");
    require(json_object_array_length(
                field(json_object_array_get_idx(logs, 0), "top_logprobs")) == 2,
            "top logprobs");
  }
  char *chat_id = strdup(json_object_get_string(field(j, "id"))), path[256];
  require(chat_id != NULL, "chat id");
  json_object_put(j);
  json_object_put(r);
  snprintf(path, sizeof(path), "/chat/completions/%s", chat_id);
  j = json_transfer(api, path, "GET", NULL, 200);
  require(json_object_array_length(field(j, "choices")) == 3, "stored choices");
  json_object_put(j);
  j = json_transfer(api, path, "POST", "{\"metadata\":{\"task\":\"updated\"}}",
                    200);
  require(!strcmp(json_object_get_string(field(field(j, "metadata"), "task")),
                  "updated"),
          "metadata update");
  json_object_put(j);
  j = json_transfer(api, path, "POST", "{\"metadata\":{\"task\":7}}", 400);
  require(!strcmp(json_object_get_string(field(field(j, "error"), "code")),
                  "invalid_metadata"),
          "invalid metadata value");
  json_object_put(j);
  j = json_transfer(api, path, "GET", NULL, 200);
  require(!strcmp(json_object_get_string(field(field(j, "metadata"), "task")),
                  "updated"),
          "invalid metadata preserves stored value");
  json_object_put(j);
  j = json_transfer(
      api,
      "/chat/"
      "completions?model=cpu-test-fixture&metadata%5Btask%5D=updated&limit=1",
      "GET", NULL, 200);
  require(
      json_object_array_length(field(j, "data")) == 1 &&
          !strcmp(json_object_get_string(field(
                      json_object_array_get_idx(field(j, "data"), 0), "id")),
                  chat_id),
      "filtered completion list");
  json_object_put(j);
  r = chat(",\"store\":true,\"metadata\":{\"task\":\"second\"}");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  char *second_id = strdup(json_object_get_string(field(j, "id")));
  require(second_id != NULL, "second stored id");
  json_object_put(j);
  json_object_put(r);
  j = json_transfer(api, "/chat/completions?model=cpu-test-fixture&order=desc&limit=2",
                    "GET", NULL, 200);
  json_object *chat_list = field(j, "data");
  require(json_object_array_length(chat_list) == 2 &&
              !strcmp(json_object_get_string(field(
                          json_object_array_get_idx(chat_list, 0), "id")),
                      second_id) &&
              !strcmp(json_object_get_string(field(
                          json_object_array_get_idx(chat_list, 1), "id")),
                      chat_id),
          "stored list descending order");
  json_object_put(j);
  char second_path[256];
  snprintf(second_path, sizeof(second_path), "/chat/completions/%s", second_id);
  j = json_transfer(api, second_path, "DELETE", NULL, 200);
  json_object_put(j);
  free(second_id);
  j = json_transfer(api, "/chat/completions?model=cpu-test-fixture&order=desc&limit=2",
                    "GET", NULL, 200);
  chat_list = field(j, "data");
  require(json_object_array_length(chat_list) >= 1 &&
              !strcmp(json_object_get_string(field(
                          json_object_array_get_idx(chat_list, 0), "id")),
                      chat_id),
          "deleted record hidden from stored list");
  json_object_put(j);
  j = json_transfer(api, "/chat/completions?model=missing", "GET", NULL, 200);
  require(!json_object_array_length(field(j, "data")), "empty model filter");
  json_object_put(j);
  r = chat(
      ",\"n\":3,\"stream\":true,\"stream_options\":{\"include_usage\":true}");
  char *stream = transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  stream_choices(stream);
  free(stream);
  json_object_put(r);
  r = chat(",\"logit_bias\":{\"193\":100}");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  message = field(json_object_array_get_idx(field(j, "choices"), 0), "message");
  require(
      !strcmp(json_object_get_string(field(message, "content")), "AAAAAAAA"),
      "fixture bias applied");
  json_object_put(j);
  json_object_put(r);
  r = chat(",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read\","
           "\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":"
           "{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"],"
           "\"additionalProperties\":false}}}],\"tool_choice\":\"required\"");
  j = json_transfer(api, "/chat/completions", "POST", nb_encoded(r), 200);
  message = field(json_object_array_get_idx(field(j, "choices"), 0), "message");
  json_object *tool_call =
      json_object_array_get_idx(field(message, "tool_calls"), 0);
  require(
      lie_json_literal(field(field(tool_call, "function"), "name"), "read") &&
          strstr(json_object_get_string(
                     field(field(tool_call, "function"), "arguments")),
                 "fixture.txt"),
      "strict canonical function call");
  json_object_put(j);
  json_object_put(r);
  const char *history_tools =
      "[{\"type\":\"function\",\"name\":\"read\",\"parameters\":{\"type\":"
      "\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{"
      "\"type\":\"integer\"},\"options\":{\"type\":\"object\"}},\"required\":["
      "\"path\"],\"additionalProperties\":false}}]";
  char tool_body[2048];
  snprintf(tool_body, sizeof(tool_body),
           "{\"model\":\"cpu-test-fixture\",\"input\":\"TOOL\",\"tools\":%s,"
           "\"max_output_tokens\":256}",
           history_tools);
  j = json_transfer(api, "/responses", "POST", tool_body, 200);
  json_object *function_item = NULL;
  for (size_t i = 0; i < json_object_array_length(field(j, "output")); ++i) {
    json_object *item = json_object_array_get_idx(field(j, "output"), i);
    if (lie_json_literal(field(item, "type"), "function_call"))
      function_item = item;
  }
  require(function_item != NULL, "stored function output");
  char *function_parent = strdup(json_object_get_string(field(j, "id"))),
       *call_id =
           strdup(json_object_get_string(field(function_item, "call_id")));
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s?stream=true&starting_after=1",
           function_parent);
  stream = transfer(api, path, "GET", NULL, 200);
  response_sequences(stream, 1);
  require(strstr(stream, "response.function_call_arguments.delta") != NULL,
          "function replay arguments");
  free(stream);
  snprintf(tool_body, sizeof(tool_body),
           "{\"model\":\"cpu-test-fixture\",\"previous_response_id\":\"%s\","
           "\"tools\":%s,\"input\":[{\"type\":\"function_call_output\",\"call_"
           "id\":\"%s\",\"output\":\"OK\"}]}",
           function_parent, history_tools, call_id);
  j = json_transfer(api, "/responses", "POST", tool_body, 200);
  require(lie_json_literal(field(j, "status"), "completed"),
          "stored correlated function result");
  json_object_put(j);
  free(function_parent);
  free(call_id);
  const char *structured =
      "{\"model\":\"cpu-test-fixture\",\"input\":\"ok\",\"text\":{\"format\":{"
      "\"type\":\"json_schema\",\"name\":\"answer\",\"strict\":true,\"schema\":"
      "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},"
      "\"required\":[\"ok\"],\"additionalProperties\":false}}}}";
  j = json_transfer(api, "/responses", "POST", structured, 200);
  require(lie_json_literal(field(j, "status"), "completed") &&
              json_object_get_boolean(field(j, "store")),
          "stored structured response");
  json_object *part = json_object_array_get_idx(
      field(json_object_array_get_idx(field(j, "output"), 0), "content"), 0);
  require(!strcmp(json_object_get_string(field(part, "text")), "{\"ok\":true}"),
          "structured fixture output");
  char *id = strdup(json_object_get_string(field(j, "id")));
  json_object_put(j);
  require(id != NULL, "response id");
  snprintf(path, sizeof(path), "/responses/%s", id);
  j = json_transfer(api, path, "GET", NULL, 200);
  require(lie_json_literal(field(j, "status"), "completed"),
          "response retrieval");
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s?stream=true", id);
  stream = transfer(api, path, "GET", NULL, 200);
  uint64_t final_sequence = response_sequences(stream, -1);
  free(stream);
  snprintf(path, sizeof(path), "/responses/%s?stream=true&starting_after=3",
           id);
  stream = transfer(api, path, "GET", NULL, 200);
  require(response_sequences(stream, 3) == final_sequence,
          "same replay terminal");
  free(stream);
  snprintf(path, sizeof(path), "/responses/%s?starting_after=3", id);
  j = json_transfer(api, path, "GET", NULL, 400);
  json_object_put(j);
  j = json_transfer(
      api, "/responses", "POST",
      "{\"model\":\"cpu-test-fixture\",\"input\":\"SLOW-DECODE\","
      "\"background\":true,\"top_logprobs\":2,\"max_output_tokens\":8}",
      200);
  char *live_id = strdup(json_object_get_string(field(j, "id")));
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s?stream=true", live_id);
  stream = transfer(api, path, "GET", NULL, 200);
  response_sequences(stream, -1);
  free(stream);
  snprintf(path, sizeof(path), "/responses/%s", live_id);
  j = json_transfer(api, path, "GET", NULL, 200);
  part = json_object_array_get_idx(
      field(json_object_array_get_idx(field(j, "output"), 0), "content"), 0);
  require(json_object_array_length(field(part, "logprobs")) == 8,
          "stored logprob witnesses");
  json_object_put(j);
  free(live_id);
  r = json_object_new_object();
  json_object_object_add(r, "model",
                         json_object_new_string("cpu-test-fixture"));
  json_object_object_add(r, "instructions",
                         json_object_new_string("TRUNCATION-FIXTURE"));
  json_object *inputs = json_object_new_array(),
              *old_msg = json_object_new_object(),
              *new_msg = json_object_new_object();
  char old_text[2101];
  memset(old_text, 'x', 2100);
  old_text[2100] = 0;
  json_object_object_add(old_msg, "role", json_object_new_string("user"));
  json_object_object_add(old_msg, "content", json_object_new_string(old_text));
  json_object_array_add(inputs, old_msg);
  json_object_object_add(new_msg, "role", json_object_new_string("user"));
  json_object_object_add(new_msg, "content", json_object_new_string("ok"));
  json_object_array_add(inputs, new_msg);
  json_object_object_add(r, "input", inputs);
  json_object_object_add(r, "store", json_object_new_boolean(false));
  j = json_transfer(api, "/responses", "POST", nb_encoded(r), 400);
  json_object_put(j);
  json_object_object_add(r, "truncation", json_object_new_string("auto"));
  j = json_transfer(api, "/responses", "POST", nb_encoded(r), 200);
  require(json_object_get_int(field(field(j, "usage"), "input_tokens")) == 6,
          "automatic context truncation");
  json_object_put(j);
  json_object_put(r);
  char body[1024];
  snprintf(body, sizeof(body),
           "{\"model\":\"cpu-test-fixture\",\"previous_response_id\":\"%s\","
           "\"input\":\"continue\",\"instructions\":\"new instructions\"}",
           id);
  j = json_transfer(api, "/responses", "POST", body, 200);
  require(!strcmp(json_object_get_string(field(j, "previous_response_id")), id),
          "history correlation");
  char *next_id = strdup(json_object_get_string(field(j, "id")));
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s/input_items", next_id);
  j = json_transfer(api, path, "GET", NULL, 200);
  require(json_object_array_length(field(j, "data")) >= 3, "effective history");
  json_object_put(j);
  free(next_id);
  snprintf(path, sizeof(path), "/responses/%s/cancel", id);
  j = json_transfer(api, path, "POST", "{}", 400);
  require(lie_json_literal(field(field(j, "error"), "code"),
                           "response_not_background"),
          "foreground response cannot be cancelled");
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s", id);
  j = json_transfer(api, path, "GET", NULL, 200);
  json_object_put(j);
  j = json_transfer(api, "/responses", "POST",
                    "{\"model\":\"cpu-test-fixture\",\"input\":\"SLOW-DECODE\","
                    "\"max_output_tokens\":100,\"background\":true}",
                    200);
  require(json_object_get_boolean(field(j, "background")),
          "background enabled");
  char *bg_id = strdup(json_object_get_string(field(j, "id")));
  json_object_put(j);
  snprintf(path, sizeof(path), "/responses/%s/cancel", bg_id);
  j = json_transfer(api, path, "POST", "{}", 200);
  require(lie_json_literal(field(j, "status"), "cancelled"),
          "cancelled response");
  json_object_put(j);
  j = json_transfer(api, path, "POST", "{}", 200);
  require(lie_json_literal(field(j, "status"), "cancelled"),
          "idempotent cancellation");
  json_object_put(j);
  free(bg_id);
  snprintf(path, sizeof(path), "/responses/%s", id);
  j = json_transfer(api, path, "DELETE", NULL, 200);
  require(json_object_get_boolean(field(j, "deleted")), "delete response");
  json_object_put(j);
  j = json_transfer(api, path, "GET", NULL, 404);
  json_object_put(j);
  free(id);
  free(chat_id);
  cleanup();
  puts("OpenAI generation/state HTTP fixtures: PASS (NOT-INFERENCE)");
  return 0;
}
