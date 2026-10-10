/* SPDX-License-Identifier: MIT */
#include "lie/choices.h"
#include "lie/metrics.h"
#include "lie/records.h"
#include "lie/responses.h"
#include "lie/state.h"
#include "lie/tools.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include "output_json.h"
#include <errno.h>
#include <json-c/json.h>
#include <fcntl.h>
#include <llhttp.h>
#include <locale.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <uv.h>

#define JSON_TYPE "application/vnd.spring-boot.actuator.v3+json"
#define PROM_TYPE "text/plain; version=0.0.4; charset=utf-8"
#define MAX_RESPONSE                                                           \
  (32u * 1024u * 1024u) /* Bounded Responses done events + final projection.   \
                         */
#define MAX_BODY LIE_CHAT_BODY_BYTES
#define MAX_HEADERS (16 * 1024)
#define MAX_CONNECTIONS 64
#define TIMEOUT_NS UINT64_C(5000000000)
#define INFERENCE_TIMEOUT_NS UINT64_C(600000000000)
#define MAX_TEXT                                                               \
  MAX_RESPONSE /* Independent byte bound; storage grows on demand. */

static bool is_output_text(json_object *part) {
  json_object *type = NULL;
  return json_object_object_get_ex(part, "type", &type) &&
         lie_json_literal(type, "output_text");
}

typedef struct server server;
typedef struct connection connection;
typedef struct stored_request stored_request;
typedef struct {
  uv_poll_t poll;
  connection *parent;
  bool initialized, done, semantic_streamed;
  char *text, *reasoning;
  size_t bytes, capacity, reasoning_bytes, reasoning_capacity;
  uint64_t logprob_cursor;
  json_object *calls, *completion;
  lie_job_info info;
} choice_output;
typedef struct {
  uv_tcp_t tcp;
  server *owner;
  bool management;
} listener;
struct connection {
  uv_tcp_t tcp;
  uv_write_t write;
  llhttp_t parser;
  server *owner;
  connection *next;
  char url[2048];
  size_t url_size, headers_size, body_size, wire_size;
  uint64_t started;
  char *response, *body, *text, *reasoning;
  size_t body_capacity, text_bytes, text_capacity, reasoning_bytes,
      reasoning_capacity;
  bool response_reasoning_started;
  bool management, responded, input_done, closing, writing, streaming,
      include_usage;
  unsigned handles;
  enum { WRITE_FINAL, WRITE_STREAM, WRITE_STREAM_END } write_kind;
  uv_poll_t output_poll;
  bool poll_initialized, loan;
  lie_event event;
  lie_job *job;
  lie_record *record;
  stored_request *stored;
  lie_choices *choices;
  choice_output choice[LIE_CORE_JOBS];
  unsigned choice_count, choice_done, choice_cursor;
  bool logprobs;
  uint64_t logprob_cursor;
  json_object *wire_options;
  bool buffer_tool_turn, responses;
  bool semantic_streamed, response_text_started;
  bool debug_request_recorded;
  size_t tool_start_count;
  bool await_cancel;
  bool replay, replay_started;
  size_t replay_index;
  int64_t replay_after;
  uint64_t response_sequence;
  json_object *calls;
  char request_id[96];
  int64_t created;
};
struct server {
  uv_loop_t loop;
  listener api, management;
  uv_timer_t timer;
  uv_signal_t interrupt, terminate;
  llhttp_settings_t settings;
  connection *connections;
  size_t active;
  bool stopping;
  lie_metrics *metrics;
  lie_meter uptime, ready, connections_meter, rejected, tokens, http[3][3];
  uint64_t started;
  char instance[64];
  const char *model_id;
  lie_worker *worker;
  lie_records *records;
  stored_request *stored;
  uv_poll_t worker_poll;
  bool worker_poll_initialized;
  uint64_t request_counter, generated_seen, reasoning_seen,
      inference_timeout_ns;
  unsigned max_active;
  bool steering_enabled;
  lie_meter rejected_capacity, rejected_invalid, tool_errors, reasoning_tokens;
  lie_meter reasoning_diagnostics[4];
  uint64_t reasoning_diagnostics_seen[4];
  lie_meter phase_tokens[2], phase_duration[2], phase_mean[2], phase_chunk[2];
  lie_meter preparation_scope, preparation_active;
  lie_meter preparation_available, preparation_valid, preparation_io, preparation_tickets;
  lie_meter preparation_bytes[4], preparation_memory[4], preparation_wait;
  lie_preparation_info preparation_seen;
  uint64_t preparation_last_ns;
  lie_throughput_info throughput_seen;
  uint64_t debug_calls[2], debug_last_ns, settled_seen;
  bool debug_timings;
  bool debug_pipeline;
  bool diagnostics_enabled;
  uint64_t pipeline_last_ns, pipeline_calls;
  lie_meter diagnostic_time[8], diagnostic_bucket[4][3];
  lie_meter diagnostic_enabled, diagnostic_valid;
  lie_diagnostics_info diagnostics_seen;
  bool debug_loops;
  lie_loop_info loops_seen;
  lie_meter loop_counters[6],loop_last[3];
  bool debug_completions;
  lie_completion_info completions_seen;
  lie_meter completion_counters[6],diagnostic_shape[2][3];
  int debug_request_fd; /* Explicit private artifact directory; -1 disables. */
};
struct stored_request {
  server *owner;
  stored_request *next;
  lie_record *record;
  uv_poll_t poll;
  bool polling, closing, background, responses, store;
  json_object *options;
  json_object *completion;
  uint64_t started;
  connection *foreground;
  unsigned choices;
  lie_job *steering_choices[LIE_CORE_JOBS]; /* Retained extra choices; record owns 0. */
};
static FILE *debug_request_file(connection *c,const char *suffix){
  char name[160];
  int n=snprintf(name,sizeof(name),"%s.%s.json",c->request_id,suffix);
  if(n<0||(size_t)n>=sizeof(name))return NULL;
  int fd=openat(c->owner->debug_request_fd,name,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd<0)return NULL;
  FILE *f=fdopen(fd,"w");if(!f)close(fd);return f;
}
static void debug_request_begin(connection *c){
  if(c->owner->debug_request_fd<0)return;
  FILE *f=debug_request_file(c,"request");bool ok=false;
  if(f){ok=fwrite(c->body,1,c->body_size,f)==c->body_size;if(fclose(f))ok=false;}
  c->debug_request_recorded=ok;
  if(!ok)fprintf(stderr,"LIE request witness: %s | request write failed\n",c->request_id);
}
static bool debug_request_ids(connection *c,lie_job *job,bool prompt,unsigned choice){
  size_t needed=0;lie_status rc=prompt?lie_job_prompt_tokens(job,NULL,0,&needed):lie_job_output_tokens(job,NULL,0,&needed);
  if((rc!=LIE_OK&&rc!=LIE_BUFFER_SMALL)||needed>1048576)return false;
  int32_t *ids=needed?malloc(needed*sizeof(*ids)):NULL;if(needed&&!ids)return false;
  rc=prompt?lie_job_prompt_tokens(job,ids,needed,&needed):lie_job_output_tokens(job,ids,needed,&needed);
  if(rc!=LIE_OK){free(ids);return false;}
  char suffix[48];snprintf(suffix,sizeof(suffix),"%u.%s",choice,prompt?"prompt":"output");
  FILE *f=debug_request_file(c,suffix);bool ok=f&&fputc('[',f)!=EOF;
  for(size_t i=0;ok&&i<needed;++i)ok=fprintf(f,"%s%d",i?",":"",ids[i])>=0;
  if(ok)ok=fputs("]\n",f)>=0;
  if(f&&fclose(f))ok=false;
  free(ids);return ok;
}
static void debug_request_end(connection *c){
  if(!c->debug_request_recorded)return;
  unsigned count=c->choices?c->choice_count:c->job?1:0;
  for(unsigned k=0;k<count;++k){
    lie_job *job=c->choices?lie_choices_job(c->choices,k):c->job;
    lie_job_info i;lie_job_snapshot(job,&i);
    lie_job_completion_info completion;lie_job_completion_info_init(&completion);
    bool retired=i.retired&&lie_job_completion_snapshot(job,&completion,NULL)==LIE_OK&&completion.retired;
    bool ids=retired&&i.prepared&&debug_request_ids(c,job,true,k)&&debug_request_ids(c,job,false,k);
    json_object *j=json_object_new_object();
    json_object_object_add(j,"schema",json_object_new_string("synapse-lie.request-witness.v1"));
    json_object_object_add(j,"request_id",json_object_new_string(c->request_id));
    json_object_object_add(j,"route",json_object_new_string(c->url));
    json_object_object_add(j,"retired",json_object_new_boolean(retired));
    json_object_object_add(j,"physical_ids_complete",json_object_new_boolean(ids));
    json_object_object_add(j,"job_id",json_object_new_uint64(completion.job_id));
    json_object_object_add(j,"terminal_token",completion.terminal_token>=0?json_object_new_int(completion.terminal_token):NULL);
#define WITNESS_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(i.name))
    WITNESS_FIELD(prompt_tokens);WITNESS_FIELD(cached_tokens);WITNESS_FIELD(output_tokens);
    WITNESS_FIELD(output_token_limit);WITNESS_FIELD(reasoning_tokens);WITNESS_FIELD(reasoning_token_limit);
    WITNESS_FIELD(forced_reasoning_tokens);WITNESS_FIELD(prefill_tokens);WITNESS_FIELD(prefill_calls);
    WITNESS_FIELD(prefill_ns);WITNESS_FIELD(decode_ns);WITNESS_FIELD(cache_restore_ns);WITNESS_FIELD(cache_capture_ns);
#undef WITNESS_FIELD
    json_object_object_add(j,"finish",json_object_new_int(i.finish));
    char suffix[48];snprintf(suffix,sizeof(suffix),"%u.witness",k);
    FILE *f=debug_request_file(c,suffix);bool ok=f&&fputs(json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN),f)>=0;
    if(f&&fclose(f))ok=false;
    json_object_put(j);
    printf("LIE request witness: %s | choice %u | retired %s | physical IDs %s | metadata %s\n",
      c->request_id,k,retired?"yes":"no",ids?"saved":"unavailable",ok?"saved":"write failed");fflush(stdout);
  }
}
static bool output_append(char **p, size_t *capacity, size_t *used,
                          const char *text, size_t bytes) {
  if (bytes > MAX_TEXT - *used)
    return false;
  size_t want = *used + bytes + 1;
  if (want > *capacity) {
    size_t next = *capacity ? *capacity : 4096;
    while (next < want)
      next *= 2;
    if (next > MAX_TEXT + 1)
      next = MAX_TEXT + 1;
    char *q = realloc(*p, next);
    if (!q)
      return false;
    *p = q;
    *capacity = next;
  }
  if (bytes)
    memcpy(*p + *used, text, bytes);
  *used += bytes;
  (*p)[*used] = 0;
  return true;
}
static void close_connection(connection *c);
static void pump_job(connection *c);
static void pump_choices(connection *c);
static void pump_replay(connection *c);
static void job_error(connection *, const lie_job_info *);
static char *decorate_wire(connection *, char *, bool);
static void closed(uv_handle_t *h);
static void update_throughput(server *, bool);
static void publish_diagnostics(server *, const lie_diagnostics_info *, bool);
static void publish_loops(server *,const lie_loop_info *);
static void publish_completions(server *,const lie_completion_info *);
static char *json_text(json_object *j) {
    char *s = strdup(json_object_to_json_string_ext(j, JSON_C_TO_STRING_PLAIN));
    json_object_put(j); return s;
}
static const char *reason(int code) {
  switch (code) {
  case 200:
    return "OK";
  case 202:
    return "Accepted";
  case 501:
    return "Not Implemented";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 409:
    return "Conflict";
  case 405:
    return "Method Not Allowed";
  case 413:
    return "Content Too Large";
  case 431:
    return "Request Header Fields Too Large";
  case 429:
    return "Too Many Requests";
  case 500:
    return "Internal Server Error";
  case 502:
    return "Bad Gateway";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}
static void release_loan(connection *c) {
    if (!c->loan) return;
    if (lie_job_event_release(c->job,c->event.ticket)!=LIE_FLOW_OK) abort();
    if ((!c->closing || (c->stored && c->stored->background)) && c->event.tokens)
        (void)lie_job_event_request(c->job,c->event.tokens);
    c->loan=false;
}
static void wrote(uv_write_t *w, int status) {
    connection *c=w->data;
    free(c->response); c->response=NULL; c->writing=false;
    if (status<0) close_connection(c);
    release_loan(c);
    if (c->write_kind!=WRITE_STREAM) close_connection(c);
    else if (!c->closing) pump_job(c);
}
static void record_response(connection *c, int code) {
    size_t method=c->parser.method==HTTP_GET?0:c->parser.method==HTTP_POST?1:2;
    size_t status=code<400?0:code<500?1:2;
    (void)lie_timer_record(c->owner->metrics,c->owner->http[method][status],
                          (double)(lie_monotonic_ns()-c->started)/1e9);
}
static void queue_write(connection *c, char *owned, size_t bytes, int kind) {
  if (owned && kind != WRITE_FINAL && strncmp(owned, "HTTP/", 5)) {
    owned = decorate_wire(c, owned, true);
    bytes = owned ? strlen(owned) : 0;
  }
  if (!owned || c->closing || c->writing || bytes > MAX_RESPONSE) {
    free(owned);
    close_connection(c);
    release_loan(c);
    return;
  }
  c->response = owned;
  c->write_kind = kind;
  c->writing = true;
  c->write.data = c;
  uv_buf_t b = uv_buf_init(c->response, (unsigned)bytes);
  if (uv_write(&c->write, (uv_stream_t *)&c->tcp, &b, 1, wrote)) {
    free(c->response);
    c->response = NULL;
    c->writing = false;
    close_connection(c);
    release_loan(c);
  }
}
static void respond(connection *c, int code, const char *type,
                    const char *body) {
  if (c->responded || uv_is_closing((uv_handle_t *)&c->tcp))
    return;
  c->responded = true;
  uv_read_stop((uv_stream_t *)&c->tcp);
  if (!body || strlen(body) > MAX_RESPONSE) {
    code = 500;
    type = "application/json";
    body = "{\"error\":\"response_unavailable\"}";
  }
  char *decorated = NULL;
  if (code == 200 && c->request_id[0] && !strcmp(type, "application/json")) {
    decorated = decorate_wire(c, strdup(body), false);
    if (decorated)
      body = decorated;
  }
  size_t length = strlen(body), cap = length + 512;
  char *response = malloc(cap);
  if (!response) {
    free(decorated);
    close_connection(c);
    return;
  }
  int h = snprintf(
      response, cap,
      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: "
      "%zu\r\nConnection: close\r\nCache-Control: "
      "no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: "
      "default-src 'none'; style-src 'unsafe-inline'; script-src "
      "'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'\r\n\r\n",
      code, reason(code), type, length);
  if (h < 0 || (size_t)h >= cap || length >= cap - (size_t)h) {
    free(decorated);
    free(response);
    close_connection(c);
    return;
  }
  memcpy(response + h, body, length);
  free(decorated);
  record_response(c, code);
  queue_write(c, response, (size_t)h + length, WRITE_FINAL);
}
static void error_parameter(connection *c, int code, const char *key,
                            const char *message, const char *parameter) {
    json_object *j=json_object_new_object(), *e=json_object_new_object();
    json_object_object_add(e,"type",json_object_new_string(code>=500?"server_error":"invalid_request_error"));
    json_object_object_add(e,"param",parameter?json_object_new_string(parameter):NULL);
    json_object_object_add(e,"code",json_object_new_string(key));
    json_object_object_add(e,"message",json_object_new_string(message));
    json_object_object_add(j,"error",e);
    char *body=json_text(j); respond(c,code,"application/json",body); free(body);
}
static void error_detail(connection *c, int code, const char *key, const char *message) {
    error_parameter(c,code,key,message,NULL);
}
static void error_response(connection *c, int code, const char *key) { error_detail(c,code,key,reason(code)); }
static json_object *record_calls(lie_record_view *v) {
  if (!v->call_count)
    return NULL;
  json_object *calls = json_object_new_array();
  for (size_t i = 0; i < v->call_count; ++i) {
    json_object *call = lie_output_call_json(&v->calls[i]);
    if (!call) {
      json_object_put(calls);
      return NULL;
    }
    json_object_array_add(calls, call);
  }
  return calls;
}
static json_object *stored_object(stored_request *r) {
  if (r->completion) {
    json_object *metadata = NULL;
    if (json_object_object_get_ex(r->options, "metadata", &metadata))
      json_object_object_add(r->completion, "metadata",
                             json_object_get(metadata));
    return json_object_get(r->completion);
  }
  lie_record_view v;
  lie_record_snapshot(r->record, &v);
  json_object *calls = record_calls(&v), *object = NULL;
  if (r->responses) {
    object = lie_response_object(v.id, r->owner->model_id, v.created, v.text,
                                 v.bytes, calls, v.done ? &v.info : NULL);
    if (v.done &&
        (v.info.finish == LIE_FINISH_STOP ||
         v.info.finish == LIE_FINISH_LENGTH) &&
        (v.reasoning_bytes || v.info.reasoning_tokens))
      lie_response_add_reasoning(
          object, v.id, v.reasoning_content, v.reasoning_bytes,
          v.info.finish == LIE_FINISH_LENGTH ? "incomplete" : "completed");
  } else if (v.done && (v.info.finish == LIE_FINISH_STOP ||
                        v.info.finish == LIE_FINISH_LENGTH)) {
    json_object *message = json_object_new_object();
    json_object_object_add(message, "role",
                           json_object_new_string("assistant"));
    json_object_object_add(
        message, "content",
        v.bytes || !calls ? json_object_new_string_len(v.text, (int)v.bytes)
                          : NULL);
    if (v.reasoning_bytes)
      json_object_object_add(message, "reasoning_content",
                             json_object_new_string_len(
                                 v.reasoning_content, (int)v.reasoning_bytes));
    if (calls)
      json_object_object_add(message, "tool_calls", json_object_get(calls));
    char *text = lie_wire_message(v.id, r->owner->model_id, v.created, message,
                                  &v.info, false, false);
    json_object_put(message);
    if (text) {
      object = json_tokener_parse(text);
      free(text);
    }
  }
  json_object_put(calls);
  if (!object)
    return NULL;
  if (v.done && lie_record_input(r->record)->generation.logprobs) {
    json_object *output = NULL;
    if (r->responses && json_object_object_get_ex(object, "output", &output)) {
      for (size_t i = 0; i < json_object_array_length(output); ++i) {
        json_object *parts = NULL;
        if (json_object_object_get_ex(json_object_array_get_idx(output, i),
                                      "content", &parts))
          for (size_t k = 0; k < json_object_array_length(parts); ++k)
            if (is_output_text(json_object_array_get_idx(parts, k)))
              json_object_object_add(
                  json_object_array_get_idx(parts, k), "logprobs",
                  lie_wire_logprobs(lie_record_job(r->record), 0,
                                    v.info.output_tokens));
      }
    } else if (!r->responses && !calls &&
               json_object_object_get_ex(object, "choices", &output)) {
      json_object *logs = json_object_new_object();
      json_object_object_add(logs, "content",
                             lie_wire_logprobs(lie_record_job(r->record), 0,
                                               v.info.output_tokens));
      json_object_object_add(logs, "refusal", NULL);
      json_object_object_add(json_object_array_get_idx(output, 0), "logprobs",
                             logs);
    }
  }
  json_object_object_foreach(r->options, k, x)
      json_object_object_add(object, k, json_object_get(x));
  json_object_object_add(object, "store", json_object_new_boolean(r->store));
  if (r->responses)
    json_object_object_add(object, "background",
                           json_object_new_boolean(r->background));
  return object;
}
static stored_request *stored_find(server *s, const char *id, bool responses) {
  lie_record *record = lie_records_get(s->records, id, (int64_t)time(NULL));
  if (!record)
    return NULL;
  lie_record_release(record);
  for (stored_request *r = s->stored; r; r = r->next) {
    lie_record_view v;
    lie_record_snapshot(r->record, &v);
    if (r->responses == responses && !strcmp(v.id, id))
      return r;
  }
  return NULL;
}
static bool steering_plan_parse(connection *c,json_object *root,
                                lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],
                                lie_steering_schedule *plan){
  json_object *array=NULL;
  if(!json_object_object_get_ex(root,"dir_steering_plan",&array))return true;
  /* Reject duplicate keys before json-c normalization, including the field itself. */
  oj_node *unique=oj_parse(c->body,c->body_size);if(!unique)return false;oj_free(unique);
  if(!json_object_is_type(array,json_type_array))return false;
  size_t count=json_object_array_length(array);
  if(!count||count>LIE_STEERING_SCHEDULE_MAX)return false;
  lie_worker_info wi;lie_worker_snapshot(c->owner->worker,&wi);
  for(size_t i=0;i<count;++i){
    json_object *row=json_object_array_get_idx(array,i),*position=NULL;
    if(!json_object_is_type(row,json_type_object)||json_object_object_length(row)!=3||
       !json_object_object_get_ex(row,"position",&position)||!json_object_is_type(position,json_type_int)||
       json_object_get_int64(position)<0)return false;
    steps[i].position=json_object_get_uint64(position);
    if(steps[i].position>=wi.model.context_tokens||(i&&steps[i-1].position>=steps[i].position))return false;
    lie_steering_settings_init(&steps[i].settings,true);
    const char *keys[]={"ffn","attention"};float *values[]={&steps[i].settings.ffn,&steps[i].settings.attention};
    for(unsigned k=0;k<2;++k){json_object *v=NULL;
      if(!json_object_object_get_ex(row,keys[k],&v)||
         (!json_object_is_type(v,json_type_int)&&!json_object_is_type(v,json_type_double)))return false;
      double x=json_object_get_double(v);if(!isfinite(x)||fabs(x)>100)return false;
      *values[k]=(float)(x==0?0:x);
    }
  }
  *plan=(lie_steering_schedule){LIE_STEERING_SCHEDULE_ABI,sizeof(*plan),count,steps};return true;
}
/* Optional LIE extension for a retained generation/choice. Admission
 * and snapshots only: this libuv thread never runs or waits for inference. */
static void stored_steering(connection *c,stored_request *r,const char *id,
                            unsigned choice,bool explicit_choice){
  if(r->choices>1&&!explicit_choice){error_response(c,409,"steering_choice_required");return;}
  if(choice>=r->choices){error_response(c,400,"invalid_steering_choice");return;}
  if(choice&&!c->owner->steering_enabled){error_response(c,501,"steering_unavailable");return;}
  lie_job *job=choice?r->steering_choices[choice]:lie_record_job(r->record);
  if(!job){error_response(c,409,"steering_job_unavailable");return;}
  uint64_t ticket=0;
  if(c->parser.method==HTTP_POST){
    bool valid=false;oj_node *unique=c->body_size<=2048?oj_parse(c->body,c->body_size):NULL;
    json_object *root=unique?lie_json_parse(c->body,c->body_size,&valid):NULL;oj_free(unique);
    lie_steering_settings settings;lie_steering_settings_init(&settings,true);
    valid=valid&&json_object_is_type(root,json_type_object)&&json_object_object_length(root)==2;
    const char *keys[]={"ffn","attention"};float *values[]={&settings.ffn,&settings.attention};
    for(unsigned i=0;valid&&i<2;++i){json_object *v=NULL;json_object_object_get_ex(root,keys[i],&v);double x=json_object_get_double(v);
      valid=(json_object_is_type(v,json_type_int)||json_object_is_type(v,json_type_double))&&isfinite(x)&&fabs(x)<=100;
      if(valid)*values[i]=(float)(x==0?0:x);
    }
    json_object_put(root);
    if(!valid){error_response(c,400,"invalid_steering_scales");return;}
    lie_error error={0};lie_status status=lie_job_change_steering(job,&settings,&ticket,&error);
    if(status!=LIE_OK){
      int code=status==LIE_UNSUPPORTED?501:status==LIE_INVALID?400:status==LIE_BACKEND_FAILED?500:409;
      error_detail(c,code,status==LIE_UNSUPPORTED?"steering_unavailable":status==LIE_RESOURCE_LIMIT?"steering_change_pending":"steering_change_refused",error.message);return;
    }
  }
  lie_job_steering_info info={.abi_version=LIE_JOB_STEERING_ABI,.struct_bytes=sizeof(info)};
  if(lie_job_steering_snapshot(job,&info,NULL)!=LIE_OK){error_response(c,500,"steering_snapshot_unavailable");return;}
  json_object *out=json_object_new_object(),*policy=NULL,*last=NULL;
  json_object_object_add(out,"object",json_object_new_string("synapse-lie.steering"));
  json_object_object_add(out,"id",json_object_new_string(id));
  json_object_object_add(out,"choice",json_object_new_int64(choice));
  if(ticket)json_object_object_add(out,"ticket",json_object_new_uint64(ticket));
  json_object_object_add(out,"pending",json_object_new_boolean(info.pending));
  json_object_object_add(out,"submitted",json_object_new_uint64(info.submitted));
  json_object_object_add(out,"completed",json_object_new_uint64(info.completed));
  json_object *requested=NULL;
  if(info.submitted){requested=json_object_new_object();
    json_object_object_add(requested,"ffn",json_object_new_double(info.requested.ffn));
    json_object_object_add(requested,"attention",json_object_new_double(info.requested.attention));
  }
  json_object_object_add(out,"requested",requested);
  if(info.completed){last=json_object_new_object();
    json_object_object_add(last,"ticket",json_object_new_uint64(info.completed));
    json_object_object_add(last,"status",json_object_new_int(info.status));
    json_object_object_add(last,"applied_position",info.status==LIE_OK?json_object_new_uint64(info.applied_position):NULL);
    json_object_object_add(last,"error",info.error[0]?json_object_new_string(info.error):NULL);
  }
  json_object_object_add(out,"last_result",last);
  if(info.policy_ready){policy=json_object_new_object();char scope[65],image[65];
    for(unsigned i=0;i<32;++i){snprintf(scope+2*i,3,"%02x",info.combined_scope[i]);snprintf(image+2*i,3,"%02x",info.semantic_scope[i]);}
    json_object_object_add(policy,"ffn",json_object_new_double(info.policy.settings.ffn));
    json_object_object_add(policy,"attention",json_object_new_double(info.policy.settings.attention));
    json_object_object_add(policy,"completed_positions",json_object_new_uint64(info.policy.completed_positions));
    json_object_object_add(policy,"history_epochs",json_object_new_uint64(info.policy.history_epochs));
    json_object_object_add(policy,"combined_scope_sha256",json_object_new_string(scope));
    json_object_object_add(policy,"image_scope_sha256",json_object_new_string(image));
  }
  json_object_object_add(out,"policy",policy);
  lie_steering_schedule_info planned={.abi_version=LIE_STEERING_SCHEDULE_ABI,.struct_bytes=sizeof(planned)};
  if(lie_job_steering_schedule_snapshot(job,&planned,NULL)!=LIE_OK){json_object_put(out);error_response(c,500,"steering_snapshot_unavailable");return;}
  json_object *schedule=NULL;
  if(planned.count){schedule=json_object_new_object();json_object *steps=json_object_new_array();
    json_object_object_add(schedule,"count",json_object_new_uint64(planned.count));
    json_object_object_add(schedule,"completed",json_object_new_uint64(planned.completed));
    json_object_object_add(schedule,"applied",json_object_new_uint64(planned.applied));
    json_object_object_add(schedule,"terminal",json_object_new_boolean(planned.terminal));
    for(size_t i=0;i<planned.count;++i){json_object *row=json_object_new_object();
      json_object_object_add(row,"position",json_object_new_uint64(planned.steps[i].position));
      json_object_object_add(row,"ffn",json_object_new_double(planned.steps[i].settings.ffn));
      json_object_object_add(row,"attention",json_object_new_double(planned.steps[i].settings.attention));
      json_object_object_add(row,"attempted",json_object_new_boolean(planned.results[i].attempted));
      json_object_object_add(row,"applied",json_object_new_boolean(planned.results[i].applied));
      json_object_object_add(row,"status",planned.results[i].attempted||planned.terminal?json_object_new_int(planned.results[i].status):NULL);
      json_object_object_add(row,"actual_position",planned.results[i].attempted?json_object_new_uint64(planned.results[i].actual_position):NULL);
      json_object_array_add(steps,row);
    }
    json_object_object_add(schedule,"steps",steps);
  }
  json_object_object_add(out,"schedule",schedule);
  char *body=json_text(out);respond(c,ticket?202:200,"application/json",body);free(body);
}
static void stored_release_choices(stored_request *r){
  for(unsigned i=1;i<r->choices;++i){if(r->steering_choices[i])lie_job_release(r->steering_choices[i]);r->steering_choices[i]=NULL;}
}
static void stored_closed(uv_handle_t *h) {
  stored_request *r = h->data;
  stored_release_choices(r);
  lie_record_release(r->record);
  json_object_put(r->options);
  json_object_put(r->completion);
  free(r);
}
static void stored_dispose(stored_request *r) {
  if (r->closing)
    return;
  r->closing = true;
  stored_request **p = &r->owner->stored;
  while (*p && *p != r)
    p = &(*p)->next;
  if (*p)
    *p = r->next;
  if (r->polling) {
    uv_poll_stop(&r->poll);
    uv_close((uv_handle_t *)&r->poll, stored_closed);
  } else {
    stored_release_choices(r);
    lie_record_release(r->record);
    json_object_put(r->options);
    json_object_put(r->completion);
    free(r);
  }
}
static void stored_event(uv_poll_t *poll, int status, int events) {
  stored_request *r = poll->data;
  if (status < 0 || !(events & UV_READABLE)) {
    lie_job_cancel(lie_record_job(r->record));
    uv_poll_stop(poll);
    return;
  }
  lie_job_event_drain(lie_record_job(r->record));
  if (!lie_record_pump(r->record)) {
    lie_job_cancel(lie_record_job(r->record));
  }
  lie_record_view v;
  lie_record_snapshot(r->record, &v);
  if (v.done)
    uv_poll_stop(poll);
  for (connection *c = r->owner->connections; c; c = c->next)
    if (c->replay && c->record == r->record)
      pump_replay(c);
}
static bool stored_start(stored_request *r) {
  if (r->polling)
    return true;
  lie_job *job = lie_record_job(r->record);
  if (!job)
    return false;
  if (uv_poll_init(&r->owner->loop, &r->poll, lie_job_event_fd(job)))
    return false;
  r->poll.data = r;
  r->polling = true;
  if (uv_poll_start(&r->poll, UV_READABLE, stored_event))
    return false;
  return lie_record_pump(r->record);
}
static json_object *stored_options(lie_chat_request *request, bool responses) {
  json_object *root = request->json_owner, *options = json_object_new_object(),
              *source = NULL;
  if (responses) {
    json_object_object_get_ex(root, "lie_response", &source);
    root = source;
  }
  const char *keys[] = {"instructions",
                        "previous_response_id",
                        "metadata",
                        "temperature",
                        "top_k",
                        "min_p",
                        "seed",
                        "frequency_penalty",
                        "presence_penalty",
                        "repeat_penalty", "repeat_last_n", "dry_multiplier", "dry_base",
                        "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers",
                        "top_p",
                        "max_output_tokens",
                        "text",
                        "tools",
                        "tool_choice",
                        "parallel_tool_calls",
                        "user",
                        "safety_identifier",
                        "service_tier",
                        "reasoning",
                        "chat_template_kwargs",
                        "reasoning_effort", "reasoning_budget"};
  for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); ++i) {
    if (!responses && strcmp(keys[i], "metadata") && strcmp(keys[i], "user") &&
        strcmp(keys[i], "service_tier"))
      continue;
    json_object *v = NULL;
    if (json_object_object_get_ex(root, keys[i], &v) &&
        (v || strcmp(keys[i], "max_output_tokens")))
      json_object_object_add(options, keys[i], json_object_get(v));
  }
  json_object *tier = NULL;
  if (json_object_object_get_ex(options, "service_tier", &tier))
    json_object_object_add(options, "service_tier",
                           json_object_new_string("default"));
  return options;
}
static void project_options(connection *c, json_object *o) {
  json_object *options = c->stored ? c->stored->options : c->wire_options;
  if (options) {
    json_object_object_foreach(options, k, v) {
      if (c->responses || !strcmp(k, "metadata") || !strcmp(k, "user") ||
          !strcmp(k, "service_tier"))
        json_object_object_add(o, k, json_object_get(v));
    }
  }
  if (c->responses && !c->replay) {
    json_object_object_add(
        o, "store", json_object_new_boolean(c->stored && c->stored->store));
    json_object_object_add(
        o, "background",
        json_object_new_boolean(c->stored && c->stored->background));
  }
}
static char *decorate_wire(connection *c, char *owned, bool stream) {
  if (!owned)
    return NULL;
  if (c->responses && stream && !c->logprobs &&
      !strncmp(owned, "event: response.output_text.delta\n", 34))
    return owned;
  if (!c->reasoning_bytes && !c->logprobs && !c->stored && !c->wire_options)
    return owned;
  size_t capacity = strlen(owned) + 4096, length = 0;
  char *out = malloc(capacity);
  if (!out) {
    free(owned);
    return NULL;
  }
  const char *p = owned;
  do {
    const char *end = stream ? strstr(p, "\n\n") : p + strlen(p);
    if (!end) {
      free(owned);
      free(out);
      return NULL;
    }
    const char *data = stream ? strstr(p, "data: ") : p;
    size_t prefix = stream ? (size_t)(data ? data + 6 - p : 0) : 0;
    if (!data || data >= end) {
      free(owned);
      free(out);
      return NULL;
    }
    char *raw = strndup(p + prefix, (size_t)(end - p) - prefix);
    json_object *o = raw && raw[0] == '{' ? json_tokener_parse(raw) : NULL;
    if (o) {
      json_object *response = NULL, *choices = NULL, *type = NULL;
      if (json_object_object_get_ex(o, "response", &response))
        project_options(c, response);
      else if (!stream || json_object_object_get_ex(o, "choices", &choices))
        project_options(c, o);
      if (c->reasoning_bytes && !stream) {
        if (c->responses) {
          json_object *status = NULL;
          json_object_object_get_ex(o, "status", &status);
          lie_response_add_reasoning(
              o, c->request_id, c->reasoning, c->reasoning_bytes,
              lie_json_literal(status, "incomplete") ? "incomplete"
                                                     : "completed");
        } else if (json_object_object_get_ex(o, "choices", &choices) &&
                   !c->choices)
          for (size_t i = 0; i < json_object_array_length(choices); ++i) {
            json_object *message = NULL;
            json_object_object_get_ex(json_object_array_get_idx(choices, i),
                                      "message", &message);
            if (message)
              json_object_object_add(
                  message, "reasoning_content",
                  json_object_new_string_len(c->reasoning,
                                             (int)c->reasoning_bytes));
          }
      }
      if (c->logprobs && c->job) {
        lie_job_info info;
        lie_job_snapshot(c->job, &info);
        size_t offset = stream ? c->logprob_cursor : 0,
               count = stream
                           ? (size_t)(c->event.token_offset + c->event.tokens)
                           : info.output_tokens;
        if (count < offset)
          count = offset;
        count -= offset;
        if (choices || json_object_object_get_ex(o, "choices", &choices)) {
          for (size_t i = 0; i < json_object_array_length(choices); ++i) {
            json_object *choice = json_object_array_get_idx(choices, i),
                        *message = NULL, *content = NULL, *calls = NULL;
            json_object_object_get_ex(choice, stream ? "delta" : "message",
                                      &message);
            json_object_object_get_ex(message, "content", &content);
            json_object_object_get_ex(message, "tool_calls", &calls);
            if (content && json_object_get_string_len(content) && !calls) {
              json_object *logs = lie_wire_logprobs(c->job, offset, count);
              json_object *logobj = json_object_new_object();
              json_object_object_add(logobj, "content", logs);
              json_object_object_add(logobj, "refusal", NULL);
              json_object_object_add(choice, "logprobs", logobj);
              if (stream)
                c->logprob_cursor += count;
            } else
              json_object_object_add(choice, "logprobs", NULL);
          }
        }
        if (c->responses) {
          json_object_object_get_ex(o, "type", &type);
          if (type && lie_json_literal(type, "response.output_text.delta")) {
            json_object_object_add(o, "logprobs",
                                   lie_wire_logprobs(c->job, offset, count));
            c->logprob_cursor += count;
          }
          json_object *target = response  ? response
                                : !stream ? o
                                          : NULL,
                      *output = NULL;
          if (target && json_object_object_get_ex(target, "output", &output))
            for (size_t i = 0; i < json_object_array_length(output); ++i) {
              json_object *item = json_object_array_get_idx(output, i),
                          *parts = NULL;
              if (json_object_object_get_ex(item, "content", &parts))
                for (size_t k = 0; k < json_object_array_length(parts); ++k)
                  if (is_output_text(json_object_array_get_idx(parts, k)))
                    json_object_object_add(
                        json_object_array_get_idx(parts, k), "logprobs",
                        lie_wire_logprobs(c->job, 0, info.output_tokens));
            }
        }
      }
      free(raw);
      raw = strdup(json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN));
      json_object_put(o);
    }
    if (!raw) {
      free(owned);
      free(out);
      return NULL;
    }
    size_t n = strlen(raw) + prefix + (stream ? 2 : 0);
    if (n > MAX_RESPONSE - length) {
      free(raw);
      free(owned);
      free(out);
      return NULL;
    }
    if (length + n + 1 > capacity) {
      capacity = length + n + 4096;
      char *next = realloc(out, capacity);
      if (!next) {
        free(raw);
        free(owned);
        free(out);
        return NULL;
      }
      out = next;
    }
    memcpy(out + length, p, prefix);
    length += prefix;
    memcpy(out + length, raw, strlen(raw));
    length += strlen(raw);
    free(raw);
    if (stream) {
      memcpy(out + length, "\n\n", 2);
      length += 2;
    }
    p = stream ? end + 2 : end;
  } while (*p);
  out[length] = 0;
  free(owned);
  return out;
}
static char *wire_join(char *a, char *b) {
  if (!a || !b) {
    free(a);
    free(b);
    return NULL;
  }
  size_t n = strlen(a), m = strlen(b);
  char *out = m <= MAX_RESPONSE - n ? malloc(n + m + 1) : NULL;
  if (out) {
    memcpy(out, a, n);
    memcpy(out + n, b, m + 1);
  }
  free(a);
  free(b);
  return out;
}
static void choice_event(uv_poll_t *poll, int status, int events) {
  choice_output *row = poll->data;
  if (status < 0 || !(events & UV_READABLE)) {
    close_connection(row->parent);
    return;
  }
  connection *c = row->parent;
  unsigned index = (unsigned)(row - c->choice);
  lie_job_event_drain(lie_choices_job(c->choices, index));
  pump_choices(c);
}
static json_object *choices_completion(connection *c) {
  json_object *out = NULL, *choices = json_object_new_array();
  uint64_t tokens = 0, reasoning_tokens = 0;
  unsigned prompt = 0;
  for (unsigned i = 0; i < c->choice_count; ++i) {
    json_object *child = c->choice[i].completion, *list = NULL;
    if (!child || !json_object_object_get_ex(child, "choices", &list)) {
      json_object_put(choices);
      json_object_put(out);
      return NULL;
    }
    if (!out && json_object_deep_copy(child, &out, NULL)) {
      json_object_put(choices);
      return NULL;
    }
    json_object_array_add(choices,
                          json_object_get(json_object_array_get_idx(list, 0)));
    tokens += c->choice[i].info.output_tokens;
    reasoning_tokens += c->choice[i].info.reasoning_tokens;
    prompt = c->choice[i].info.prompt_tokens;
  }
  json_object_object_add(out, "choices", choices);
  json_object *usage = json_object_new_object();
  json_object_object_add(usage, "prompt_tokens", json_object_new_int64(prompt));
  json_object_object_add(usage, "completion_tokens",
                         json_object_new_uint64(tokens));
  json_object_object_add(usage, "total_tokens",
                         json_object_new_uint64(prompt + tokens));
  json_object *details = json_object_new_object();
  json_object_object_add(details, "reasoning_tokens",
                         json_object_new_uint64(reasoning_tokens));
  json_object_object_add(usage, "completion_tokens_details", details);
  json_object_object_add(out, "usage", usage);
  json_object_object_del(out, "lie_timings");
  return out;
}
static void pump_choices(connection *c) {
  if (c->closing || c->writing)
    return;
  if (c->streaming && !c->responded) {
    bool prepared = false;
    for (unsigned i = 0; i < c->choice_count; ++i) {
      lie_job_info info;
      lie_job_snapshot(lie_choices_job(c->choices, i), &info);
      if (info.retired && (info.finish == LIE_FINISH_INVALID ||
                           info.finish == LIE_FINISH_BACKEND)) {
        job_error(c, &info);
        return;
      }
      prepared |= info.prepared;
    }
    if (!prepared)
      return;
    char *intro = strdup("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
                         "charset=utf-8\r\nConnection: close\r\nCache-Control: "
                         "no-store\r\nX-Accel-Buffering: no\r\n\r\n");
    for (unsigned i = 0; i < c->choice_count && intro; ++i)
      intro = wire_join(
          intro,
          lie_wire_reindex(lie_wire_chunk(c->request_id, c->owner->model_id,
                                          c->created, "", 0, true),
                           i, false));
    c->responded = true;
    record_response(c, 200);
    queue_write(c, intro, intro ? strlen(intro) : 0, WRITE_STREAM);
    return;
  }
  for (unsigned scan = 0; scan < c->choice_count; ++scan) {
    unsigned i = (c->choice_cursor + scan) % c->choice_count;
    choice_output *row = &c->choice[i];
    if (row->done)
      continue;
    c->job = lie_choices_job(c->choices, i);
    for (;;) {
      lie_flow_status rc = c->record && i == 0
                               ? lie_record_next(c->record, &c->event)
                               : lie_job_event_next(c->job, &c->event);
      if (rc == LIE_FLOW_WOULD_BLOCK || rc == LIE_FLOW_CLOSED)
        break;
      if (rc != LIE_FLOW_OK) {
        close_connection(c);
        return;
      }
      bool terminal = c->event.kind == LIE_EVENT_TURN_END;
      if (!terminal)
        c->loan = true;
      if (c->event.kind == LIE_EVENT_PROGRESS) {
        release_loan(c);
        continue;
      }
      if(c->event.kind==LIE_EVENT_TOOL_START || c->event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        if(c->streaming) {
          char *chunk=lie_wire_reindex(lie_wire_tool_event(c->request_id,c->owner->model_id,
              c->created,c->event.call,c->event.kind==LIE_EVENT_TOOL_START),i,false);
          row->semantic_streamed=true;c->choice_cursor=(i+1)%c->choice_count;
          queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
        }
        release_loan(c);continue;
      }
      if (c->event.kind == LIE_EVENT_TOOL_CALL) {
        if (!row->calls)
          row->calls = json_object_new_array();
        json_object *call = lie_output_call_json(c->event.call);
        if (!call || !row->calls) {
          json_object_put(call);
          close_connection(c);
          release_loan(c);
          return;
        }
        json_object_array_add(row->calls, call);
        release_loan(c);
        continue;
      }
      if (c->event.kind == LIE_EVENT_REASONING) {
        if (!output_append(&row->reasoning, &row->reasoning_capacity,
                           &row->reasoning_bytes, c->event.text,
                           c->event.bytes)) {
          close_connection(c);
          release_loan(c);
          return;
        }
        if (c->streaming && c->event.bytes) {
          char *chunk =
              lie_wire_reindex(lie_wire_reasoning_chunk(
                                   c->request_id, c->owner->model_id,
                                   c->created, c->event.text, c->event.bytes),
                               i, false);
          row->semantic_streamed = true;
          c->choice_cursor = (i + 1) % c->choice_count;
          queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        release_loan(c);
        continue;
      }
      if (!output_append(&row->text, &row->capacity, &row->bytes, c->event.text,
                         c->event.bytes)) {
        close_connection(c);
        release_loan(c);
        return;
      }
      if (!terminal) {
        if (c->streaming && c->event.bytes) {
          row->semantic_streamed=true;
          c->choice_cursor = (i + 1) % c->choice_count;
          c->logprob_cursor = row->logprob_cursor;
          char *chunk = lie_wire_reindex(
              lie_wire_chunk(c->request_id, c->owner->model_id, c->created,
                             c->event.text, c->event.bytes, false),
              i, false);
          queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          row->logprob_cursor = c->logprob_cursor;
          return;
        }
        release_loan(c);
        continue;
      }
      row->info = c->event.info;
      row->done = true;
      ++c->choice_done;
      if (row->info.finish != LIE_FINISH_STOP &&
          row->info.finish != LIE_FINISH_LENGTH) {
        lie_choices_cancel(c->choices);
        if (!c->streaming)
          job_error(c, &row->info);
        else {
          char *end = lie_wire_end(c->request_id, c->owner->model_id,
                                   c->created, &row->info, false);
          queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        }
        return;
      }
      json_object *message = json_object_new_object();
      json_object_object_add(message, "role",
                             json_object_new_string("assistant"));
      json_object_object_add(
          message, "content",
          row->bytes || !row->calls
              ? json_object_new_string_len(row->text, (int)row->bytes)
              : NULL);
      if (row->reasoning_bytes)
        json_object_object_add(message, "reasoning_content",
                               json_object_new_string_len(
                                   row->reasoning, (int)row->reasoning_bytes));
      if (row->calls)
        json_object_object_add(message, "tool_calls",
                               json_object_get(row->calls));
      char *plain = lie_wire_reindex(
          lie_wire_message(c->request_id, c->owner->model_id, c->created,
                           message, &row->info, false, false),
          i, false);
      plain = decorate_wire(c, plain, false);
      row->completion = plain ? json_tokener_parse(plain) : NULL;
      free(plain);
      if (!row->completion) {
        json_object_put(message);
        close_connection(c);
        return;
      }
      bool last = c->choice_done == c->choice_count;
      char *chunk = NULL;
      if (c->streaming) {
        c->logprob_cursor = 0;
        chunk =
            c->buffer_tool_turn && !row->semantic_streamed
                ? lie_wire_message(c->request_id, c->owner->model_id,
                                   c->created, message, &row->info, true, false)
                : lie_wire_end(c->request_id, c->owner->model_id, c->created,
                               &row->info, false);
        chunk = lie_wire_reindex(chunk, i, false);
      }
      json_object_put(message);
      if (last) {
        json_object *complete = choices_completion(c);
        if (!complete) {
          free(chunk);
          close_connection(c);
          return;
        }
        if (c->stored) {
          size_t charge = strlen(json_object_to_json_string_ext(
                              complete, JSON_C_TO_STRING_PLAIN)) *
                              8 +
                          8192;
          if (!lie_record_charge(c->stored->record, charge)) {
            lie_record_view v;
            lie_record_snapshot(c->stored->record, &v);
            lie_records_delete(c->owner->records, v.id);
            json_object_put(complete);
            free(chunk);
            if (c->streaming) {
              char *failure =
                  strdup("data: "
                         "{\"error\":{\"message\":\"response_store_full\","
                         "\"type\":\"server_error\",\"code\":\"response_store_"
                         "full\"}}\n\ndata: [DONE]\n\n");
              queue_write(c, failure, failure ? strlen(failure) : 0,
                          WRITE_STREAM_END);
            } else
              error_response(c, 429, "response_store_full");
            return;
          }
          c->stored->completion = json_object_get(complete);
        }
        if (!c->streaming) {
          c->logprobs = false;
          char *body = json_text(complete);
          respond(c, 200, "application/json", body);
          free(body);
          return;
        }
        if (c->include_usage) {
          json_object *usage = NULL;
          json_object_object_get_ex(complete, "usage", &usage);
          json_object_object_add(complete, "choices", json_object_new_array());
          json_object_object_add(complete, "usage", json_object_get(usage));
          const char *json =
              json_object_to_json_string_ext(complete, JSON_C_TO_STRING_PLAIN);
          size_t n = strlen(json) + 9;
          char *u = malloc(n);
          if (u)
            snprintf(u, n, "data: %s\n\n", json);
          chunk = wire_join(chunk, u);
        }
        json_object_put(complete);
        chunk = wire_join(chunk, strdup("data: [DONE]\n\n"));
        queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM_END);
        return;
      }
      if (c->streaming) {
        c->choice_cursor = (i + 1) % c->choice_count;
        queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      break;
    }
  }
}
static void job_error(connection *c, const lie_job_info *info) {
    bool invalid=info->finish==LIE_FINISH_INVALID;
    error_detail(c,invalid?400:503,invalid?"invalid_request":"inference_failed",
                 info->error[0]?info->error:"inference_failed");
}
static uint32_t output_policy_limit(server *s) {
  lie_generation_policy p;
  lie_generation_policy_init(&p);
  if (s->worker)
    (void)lie_core_generation_policy_snapshot(s->worker, &p, NULL);
  return p.max_output_tokens;
}
static bool backend_ready(server *s) {
    if (!s->worker || s->stopping) return false;
    lie_worker_info info; lie_worker_snapshot(s->worker,&info);
    return info.state==LIE_READY;
}
static void output_event(uv_poll_t *poll, int status, int events) {
    connection *c=poll->data;
    if (status<0 || !(events&UV_READABLE)) { close_connection(c); return; }
    (void)lie_job_event_drain(c->job);
    pump_job(c);
}
/* Observers replay the C journal. Only the original foreground/background
 * consumer drains the job fd and returns inference credits. */
static void pump_replay(connection *c) {
  if (c->closing || c->writing || !c->record)
    return;
  lie_record_view v;
  lie_record_snapshot(c->record, &v);
  const lie_core_request *input = lie_record_input(c->record);
  for (;;) {
    char *part = NULL;
    bool terminal = false;
    if (!c->replay_started) {
      c->replay_started = true;
      part = lie_response_begin(v.id, c->owner->model_id, v.created,
                                &c->response_sequence, false);
      c->response_text_started = false;
    } else if (c->replay_index < lie_record_event_count(c->record)) {
      if (!lie_record_replay(c->record, c->replay_index++, &c->event)) {
        close_connection(c);
        return;
      }
      if (c->event.kind == LIE_EVENT_REASONING && c->event.bytes) {
        part = lie_response_reasoning_event(v.id, c->event.text, c->event.bytes,
                                            &c->response_sequence,
                                            &c->response_reasoning_started);
      } else if (c->event.kind == LIE_EVENT_TOOL_START ||
                 c->event.kind == LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        bool start=c->event.kind==LIE_EVENT_TOOL_START;
        part = lie_response_tool_event(
            v.id, c->event.call, start,
            c->event.call->index + (c->response_text_started ? 1 : 0) +
                (c->response_reasoning_started ? 1 : 0),
            &c->response_sequence);
        if(start)c->tool_start_count=c->event.call->index+1;
      } else if (c->event.kind == LIE_EVENT_TEXT && c->event.bytes)
        part = lie_response_text_event_at(
            v.id, c->event.text, c->event.bytes, &c->response_sequence,
            &c->response_text_started, c->response_reasoning_started ? 1 : 0);
      else continue;
    } else if (v.done) {
      json_object *calls = record_calls(&v);
      bool valid = v.info.finish == LIE_FINISH_STOP ||
                   v.info.finish == LIE_FINISH_LENGTH;
      part = lie_response_end_reasoning(
          v.id, c->owner->model_id, v.created, valid ? v.text : "",
          valid ? v.bytes : 0, valid ? calls : NULL, &v.info,
          &c->response_sequence, c->response_text_started, c->tool_start_count,
          v.reasoning_content, v.reasoning_bytes,
          c->response_reasoning_started);
      json_object_put(calls);
      terminal = true;
    } else
      return;
    c->job = lie_record_job(c->record);
    c->logprobs = input->generation.logprobs;
    part = decorate_wire(c, part, true);
    c->job = NULL;
    c->logprobs = false;
    part = lie_response_since(part, c->replay_after);
    if (!part) {
      close_connection(c);
      return;
    }
    if (!c->responded) {
      const char *header =
          "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
          "charset=utf-8\r\nConnection: close\r\nCache-Control: "
          "no-store\r\nX-Accel-Buffering: no\r\n\r\n";
      part = wire_join(strdup(header), part);
      c->responded = true;
      record_response(c, 200);
    }
    if (!*part) {
      free(part);
      if (terminal) {
        close_connection(c);
        return;
      }
      continue;
    }
    queue_write(c, part, strlen(part),
                terminal ? WRITE_STREAM_END : WRITE_STREAM);
    return;
  }
}
static void pump_job(connection *c) {
  if (c->replay) {
    pump_replay(c);
    return;
  }
  if (c->choices) {
    pump_choices(c);
    return;
  }
  if (c->await_cancel && !c->closing && !c->writing) {
    lie_record_view v;
    lie_record_snapshot(c->record, &v);
    if (v.done) {
      stored_request *r = stored_find(c->owner, v.id, true);
      char *body = r ? json_text(stored_object(r)) : NULL;
      respond(c, body ? 200 : 404, "application/json", body);
      free(body);
    }
    return;
  }
  if (c->closing || c->writing || !c->job)
    return;
  lie_job_info info;
  lie_job_snapshot(c->job, &info);
  if (!c->responded && info.retired &&
      (info.finish == LIE_FINISH_BACKEND ||
       info.finish == LIE_FINISH_INVALID)) {
    job_error(c, &info);
    return;
  }
  if (c->streaming && !c->responded && info.prepared) {
    const char *header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
                         "charset=utf-8\r\nConnection: close\r\nCache-Control: "
                         "no-store\r\nX-Content-Type-Options: "
                         "nosniff\r\nX-Accel-Buffering: no\r\n\r\n";
    char *intro =
        c->responses
            ? lie_response_begin(c->request_id, c->owner->model_id, c->created,
                                 &c->response_sequence, false)
            : lie_wire_chunk(c->request_id, c->owner->model_id, c->created, "",
                             0, true);
    c->response_text_started = false;
    intro = decorate_wire(c, intro, true);
    if (!intro) {
      close_connection(c);
      return;
    }
    size_t n = strlen(header) + strlen(intro);
    char *body = malloc(n + 1);
    if (body)
      snprintf(body, n + 1, "%s%s", header, intro);
    free(intro);
    c->responded = true;
    record_response(c, 200);
    queue_write(c, body, n, WRITE_STREAM);
    return;
  }
  if (c->streaming && !c->responded)
    return;
  for (;;) {
    lie_flow_status status = c->record ? lie_record_next(c->record, &c->event)
                                       : lie_job_event_next(c->job, &c->event);
    if (status == LIE_FLOW_WOULD_BLOCK || status == LIE_FLOW_CLOSED)
      return;
    if (status != LIE_FLOW_OK) {
      close_connection(c);
      return;
    }
    bool terminal = c->event.kind == LIE_EVENT_TURN_END;
    if (!terminal)
      c->loan = true;
    if (c->event.kind == LIE_EVENT_PROGRESS) {
      release_loan(c);
      continue;
    }
    if (c->event.kind == LIE_EVENT_REASONING) {
      if (!output_append(&c->reasoning, &c->reasoning_capacity,
                         &c->reasoning_bytes, c->event.text, c->event.bytes)) {
        close_connection(c);
        release_loan(c);
        return;
      }
      if (c->streaming && c->event.bytes) {
        char *chunk =
            c->responses
                ? lie_response_reasoning_event(
                      c->request_id, c->event.text, c->event.bytes,
                      &c->response_sequence, &c->response_reasoning_started)
                : lie_wire_reasoning_chunk(c->request_id, c->owner->model_id,
                                           c->created, c->event.text,
                                           c->event.bytes);
        queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      release_loan(c);
      continue;
    }
    if(c->event.kind==LIE_EVENT_TOOL_START || c->event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
      if(c->streaming) {
        bool start=c->event.kind==LIE_EVENT_TOOL_START;
        char *chunk =
            c->responses
                ? lie_response_tool_event(
                      c->request_id, c->event.call, start,
                      c->event.call->index +
                          (c->response_text_started ? 1 : 0) +
                          (c->response_reasoning_started ? 1 : 0),
                      &c->response_sequence)
                : lie_wire_tool_event(c->request_id, c->owner->model_id,
                                      c->created, c->event.call, start);
        c->semantic_streamed=true;
        if(start) c->tool_start_count=c->event.call->index+1;
        queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
      }
      release_loan(c);continue;
    }
    if (c->event.kind == LIE_EVENT_TOOL_CALL) {
      json_object *call = lie_output_call_json(c->event.call);
      if (!c->calls)
        c->calls = json_object_new_array();
      if (!call || !c->calls) {
        json_object_put(call);
        close_connection(c);
        release_loan(c);
        return;
      }
      json_object_array_add(c->calls, call);
      release_loan(c);
      continue;
    }
    const char *text = c->event.text;
    size_t bytes = c->event.bytes;
    if (terminal)
      info = c->event.info;
    if (!c->streaming || c->buffer_tool_turn || c->responses) {
      if (!output_append(&c->text, &c->text_capacity, &c->text_bytes, text,
                         bytes)) {
        close_connection(c);
        release_loan(c);
        return;
      }
      if (!terminal) {
        if (c->streaming && bytes) {
          char *chunk =
              c->responses
                  ? lie_response_text_event_at(
                        c->request_id, text, bytes, &c->response_sequence,
                        &c->response_text_started,
                        c->response_reasoning_started ? 1 : 0)
                  : lie_wire_chunk(c->request_id, c->owner->model_id,
                                   c->created, text, bytes, false);
          c->semantic_streamed=true;
          queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        release_loan(c);
        continue;
      }
      bool finished =
          info.finish == LIE_FINISH_STOP || info.finish == LIE_FINISH_LENGTH;
      if (!finished) {
        if (info.output_invalid)
          (void)lie_counter_add(c->owner->metrics, c->owner->tool_errors, 1);
        if (!c->streaming) {
          if (info.output_invalid)
            error_detail(c, 502, "invalid_tool_output", info.error);
          else
            job_error(c, &info);
        } else {
          char *end = c->responses
                          ? lie_response_end(c->request_id, c->owner->model_id,
                                             c->created, "", 0, NULL, &info,
                                             &c->response_sequence, false)
                          : lie_wire_end(c->request_id, c->owner->model_id,
                                         c->created, &info, false);
          queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        }
        return;
      }
      if (c->buffer_tool_turn) {
        json_object *message = json_object_new_object();
        if (!message) {
          close_connection(c);
          return;
        }
        json_object_object_add(message, "role",
                               json_object_new_string("assistant"));
        json_object_object_add(
            message, "content",
            c->text_bytes || !c->calls
                ? json_object_new_string_len(c->text, (int)c->text_bytes)
                : NULL);
        if (c->reasoning_bytes)
          json_object_object_add(message, "reasoning_content",
                                 json_object_new_string_len(
                                     c->reasoning, (int)c->reasoning_bytes));
        if (c->calls)
          json_object_object_add(message, "tool_calls",
                                 json_object_get(c->calls));
        char *response =
            c->responses
                ? (c->streaming
                       ? lie_response_end_reasoning(
                             c->request_id, c->owner->model_id, c->created,
                             c->text, c->text_bytes, c->calls, &info,
                             &c->response_sequence, c->response_text_started,
                             c->tool_start_count,
                             c->reasoning ? c->reasoning : "",
                             c->reasoning_bytes, c->response_reasoning_started)
                       : json_text(lie_response_object(
                             c->request_id, c->owner->model_id, c->created,
                             c->text, c->text_bytes, c->calls, &info)))
            : c->streaming && c->semantic_streamed
                ? lie_wire_end(c->request_id, c->owner->model_id, c->created,
                               &info, c->include_usage)
                : lie_wire_message(c->request_id, c->owner->model_id,
                                   c->created, message, &info, c->streaming,
                                   c->include_usage);
        json_object_put(message);
        if (c->streaming)
          queue_write(c, response, response ? strlen(response) : 0,
                      WRITE_STREAM_END);
        else {
          respond(c, 200, "application/json", response);
          free(response);
        }
        return;
      }
      if (c->responses && c->streaming) {
        char *end = lie_response_end_reasoning(
            c->request_id, c->owner->model_id, c->created, c->text,
            c->text_bytes, NULL, &info, &c->response_sequence,
            c->response_text_started, 0, c->reasoning ? c->reasoning : "",
            c->reasoning_bytes, c->response_reasoning_started);
        queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        return;
      }
      char *response =
          c->responses
              ? json_text(lie_response_object(c->request_id, c->owner->model_id,
                                              c->created, c->text,
                                              c->text_bytes, NULL, &info))
              : lie_wire_completion(c->request_id, c->owner->model_id,
                                    c->created, c->text, c->text_bytes, &info);
      respond(c, 200, "application/json", response);
      free(response);
      return;
    }
    if (!terminal) {
      if (!bytes) {
        release_loan(c);
        continue;
      }
      char *chunk = lie_wire_chunk(c->request_id, c->owner->model_id,
                                   c->created, text, bytes, false);
      queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
      return;
    }
    char *end = lie_wire_end(c->request_id, c->owner->model_id, c->created,
                             &info, c->include_usage);
    queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
    return;
  }
}
static void submit_chat(connection *c) {
  server *s = c->owner;
  if (!backend_ready(s)) {
    lie_counter_add(s->metrics, s->rejected, 1);
    error_response(c, 503, "backend_unavailable");
    return;
  }
  lie_core_request history = {0};
  void *history_storage = NULL;
  if (c->responses) {
    bool valid = false;
    json_object *root = lie_json_parse(c->body, c->body_size, &valid),
                *previous = NULL;
    if (valid &&
        json_object_object_get_ex(root, "previous_response_id", &previous) &&
        previous) {
      if (!lie_json_text(previous)) {
        json_object_put(root);
        error_response(c, 400, "invalid_previous_response_id");
        return;
      }
      stored_request *prior =
          stored_find(s, json_object_get_string(previous), true);
      if (!prior ||
          !lie_record_history(prior->record, &history, &history_storage)) {
        json_object_put(root);
        error_response(c, 400, "previous_response_unavailable");
        return;
      }
    }
    json_object_put(root);
  }
  lie_chat_request request;
  char error[256];
  char *parameter = NULL;
  bool parsed =
      c->responses
          ? lie_responses_parse_history_detailed(c->body, c->body_size, s->model_id,
                                        history_storage ? &history : NULL,
                                        &request, error, &parameter)
          : lie_chat_parse_detailed(c->body, c->body_size, s->model_id,
                                    &request, error, &parameter);
  free(history_storage);
  if (!parsed) {
    lie_counter_add(s->metrics, s->rejected_invalid, 1);
    int code = !strcmp(error, "allocation_failed") ? 500 : 400;
    error_parameter(c, code, error, parameter ?
      "Unsupported request field; see error.param." : reason(code), parameter);
    free(parameter);
    return;
  }
  free(parameter);
  lie_steering_step steering_steps[LIE_STEERING_SCHEDULE_MAX]={0};
  lie_steering_schedule steering_plan={0};
  if(!steering_plan_parse(c,request.json_owner,steering_steps,&steering_plan)){
    lie_chat_free(&request);lie_counter_add(s->metrics,s->rejected_invalid,1);
    error_response(c,400,"invalid_steering_plan");return;
  }
  c->streaming = request.stream;
  c->include_usage = request.include_usage;
  c->logprobs = request.generation.logprobs != 0;
  c->wire_options = stored_options(&request, c->responses);
  if (c->wire_options && !json_object_object_length(c->wire_options)) {
    json_object_put(c->wire_options);
    c->wire_options = NULL;
  }
  c->buffer_tool_turn = request.tool_count != 0 ||
                        request.tool_choice != LIE_TOOLS_AUTO ||
                        (c->logprobs && request.stop_count);
  c->choice_count = request.choices;
  if (!c->streaming || c->buffer_tool_turn || c->responses) {
    c->text = calloc(1, 1);
    c->text_capacity = 1;
    if (!c->text) {
      lie_chat_free(&request);
      error_response(c, 500, "allocation_failed");
      return;
    }
  }
  snprintf(c->request_id, sizeof(c->request_id), "%s%s-%llu",
           c->responses ? "resp_" : "chatcmpl-", s->instance,
           (unsigned long long)++s->request_counter);
  c->created = (int64_t)time(NULL);
  lie_core_request input;
  lie_chat_core_request(&request, &input);
  stored_request *stored = NULL;
  lie_generation_policy generation_policy;
  lie_generation_policy_init(&generation_policy);
  if (lie_core_generation_policy_snapshot(s->worker, &generation_policy,
                                          NULL) != LIE_OK) {
    lie_chat_free(&request);
    error_response(c, 503, "backend_unavailable");
    return;
  }
  if (request.max_tokens > generation_policy.max_output_tokens) {
    lie_chat_free(&request);
    error_response(c, 400, "max_output_tokens_exceeds_policy");
    return;
  }
  if (request.store || request.background) {
    stored = calloc(1, sizeof(*stored));
    json_object *source = NULL, *instructions = NULL;
    if (c->responses) {
      json_object_object_get_ex(request.json_owner, "lie_response", &source);
      json_object_object_get_ex(source, "instructions", &instructions);
    }
    unsigned auto_limit = input.max_tokens;
    if (!input.max_tokens) {
      lie_core_info core_info;
      lie_core_snapshot(s->worker, &core_info);
      input.max_tokens = core_info.model.context_tokens - 1 <
                                 generation_policy.max_output_tokens
                             ? core_info.model.context_tokens - 1
                             : generation_policy.max_output_tokens;
    }
    lie_record *record =
        stored
            ? lie_records_insert(s->records, c->request_id, c->created, &input,
                                 instructions ? 1 : 0, request.background)
            : NULL;
    input.max_tokens = auto_limit;
    if (!record) {
      free(stored);
      lie_chat_free(&request);
      error_response(c, 429, "response_store_full");
      return;
    }
    stored->started = lie_monotonic_ns();
    stored->owner = s;
    stored->record = record;
    stored->responses = c->responses;
    stored->store = request.store;
    stored->background = request.background;
    stored->choices = request.choices;
    stored->options = stored_options(&request, c->responses);
    size_t options_charge =
        stored->options ? strlen(json_object_to_json_string_ext(
                              stored->options, JSON_C_TO_STRING_PLAIN)) *
                                  8 +
                              8192
                        : 0;
    if (!stored->options || !lie_record_charge(record, options_charge)) {
      lie_records_delete(s->records, c->request_id);
      lie_record_release(record);
      json_object_put(stored->options);
      free(stored);
      lie_chat_free(&request);
      error_response(c, 429, "response_store_full");
      return;
    }
    stored->foreground = c;
    stored->next = s->stored;
    s->stored = stored;
    c->stored = stored;
    c->record = lie_records_get(s->records, c->request_id, c->created);
  }
  int result = c->choice_count > 1
                   ? lie_core_submit_choices_steering(s->worker, &input, c->choice_count,
                                             steering_plan.count?&steering_plan:NULL,
                                             &c->choices)
                   : lie_core_submit_steering(s->worker, &input,
                                             steering_plan.count?&steering_plan:NULL,&c->job);
  lie_chat_free(&request);
  if (!result && c->choices)
    c->job = lie_choices_job(c->choices, 0);
  if (result) {
    if (stored) {
      lie_records_delete(s->records, c->request_id);
      stored_dispose(stored);
      c->stored = NULL;
      lie_record_release(c->record);
      c->record = NULL;
    }
    lie_counter_add(s->metrics,
                    result == 2 ? s->rejected_capacity : s->rejected, 1);
    error_response(c,
                   result == 2   ? 429
                   : result == 3 ? 400
                                 : 503,
                   result == 2   ? "queue_full"
                   : result == 3 ? "invalid_request"
                                 : "backend_unavailable");
    return;
  }
  debug_request_begin(c);
  if (stored) {
    if (c->choices)
      lie_job_retain(c->job);
    size_t extra_charge=0;
    for(unsigned i=1;s->steering_enabled&&c->choices&&i<c->choice_count;++i){
      size_t bytes=lie_job_retention_bytes(lie_choices_job(c->choices,i));
      if(bytes>SIZE_MAX-extra_charge){extra_charge=SIZE_MAX;break;}
      extra_charge+=bytes;
    }
    if (!lie_record_charge(stored->record,extra_charge)||!lie_record_attach(stored->record, c->job)) {
      if (c->choices)
        lie_job_release(c->job);
      lie_job_cancel(c->job);
      if (c->choices) {
        lie_choices_cancel(c->choices);
        lie_choices_release(c->choices);
        c->choices = NULL;
      } else
        lie_job_release(c->job);
      c->job = NULL;
      lie_records_delete(s->records, c->request_id);
      stored_dispose(stored);
      c->stored = NULL;
      lie_record_release(c->record);
      c->record = NULL;
      error_response(c, 429, "response_store_full");
      return;
    }
    for(unsigned i=1;s->steering_enabled&&c->choices&&i<c->choice_count;++i){
      stored->steering_choices[i]=lie_choices_job(c->choices,i);
      lie_job_retain(stored->steering_choices[i]);
    }
  }
  if (c->choices) {
    free(c->text);
    free(c->reasoning);
    c->text = NULL;
    c->reasoning = NULL;
    c->text_capacity = c->reasoning_capacity = 0;
    for (unsigned i = 0; i < c->choice_count; ++i) {
      choice_output *row = &c->choice[i];
      row->parent = c;
      row->text = calloc(1, 1);
      row->capacity = 1;
      if (!row->text ||
          uv_poll_init(&s->loop, &row->poll,
                       lie_job_event_fd(lie_choices_job(c->choices, i)))) {
        close_connection(c);
        return;
      }
      row->initialized = true;
      row->poll.data = row;
      ++c->handles;
      if (uv_poll_start(&row->poll, UV_READABLE, choice_event)) {
        close_connection(c);
        return;
      }
    }
    pump_choices(c);
    return;
  }
  if (stored && stored->background && !c->streaming) {
    stored->foreground = NULL;
    if (!stored_start(stored)) {
      error_response(c, 500, "background_unavailable");
      return;
    }
    c->job = NULL;
    char *body = json_text(stored_object(stored));
    respond(c, 200, "application/json", body);
    free(body);
    return;
  }
  if (uv_poll_init(&s->loop, &c->output_poll, lie_job_event_fd(c->job))) {
    close_connection(c);
    return;
  }
  c->output_poll.data = c;
  c->poll_initialized = true;
  ++c->handles;
  if (uv_poll_start(&c->output_poll, UV_READABLE, output_event)) {
    close_connection(c);
    return;
  }
  pump_job(c);
}
static int hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}
static bool decode_component(char *s) {
    char *to = s;
    for (char *p = s; *p; ++p) {
        if (*p == '%') {
            if (!p[1] || !p[2] || hex(p[1]) < 0 || hex(p[2]) < 0) return false;
            char ch = (char)((hex(p[1]) << 4) | hex(p[2]));
            if (!ch || (unsigned char)ch < 32 || ch == 127) return false;
            *to++ = ch; p += 2;
        } else { if ((unsigned char)*p < 32) return false; *to++ = *p == '+' ? ' ' : *p; }
    }
    *to = 0; return true;
}
static bool query_tags(char *query, lie_tag *filters, size_t *count) {
    *count = 0;
    if (!query) return true;
    if (!*query) return false;
    char *p = query;
    while (p) {
        char *end = strchr(p, '&'); if (end) *end++ = 0;
        if (strncmp(p, "tag=", 4) || *count == LIE_MAX_TAGS || !decode_component(p + 4)) return false;
        char *colon = strchr(p + 4, ':'); if (!colon || colon == p + 4) return false;
        *colon = 0; filters[*count] = (lie_tag){p + 4, colon + 1}; ++*count;
        p = end;
    }
    return true;
}
static char *discovery(void) {
    const char *names[] = {"self", "health", "liveness", "readiness", "info", "metrics", "metrics-requiredMetricName", "prometheus", "llm", "monitor"};
    const char *paths[] = {"/actuator", "/actuator/health", "/actuator/health/liveness", "/actuator/health/readiness", "/actuator/info", "/actuator/metrics", "/actuator/metrics/{requiredMetricName}", "/actuator/prometheus", "/actuator/llm", "/actuator/llm/prefill", "/monitor"};
    json_object *j = json_object_new_object(), *links = json_object_new_object();
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        json_object *link = json_object_new_object();
        json_object_object_add(link, "href", json_object_new_string(paths[i]));
        json_object_object_add(link, "templated", json_object_new_boolean(i == 6));
        json_object_object_add(links, names[i], link);
    }
    json_object_object_add(j, "_links", links); return json_text(j);
}
static const char PAGE[] =
    "<!doctype html><html lang=en-US><meta charset=utf-8><title>Synapse "
    "LIE</title>"
    "<style>body{font:16px "
    "monospace;background:#171b24;color:#d8e6ef;margin:2em}pre{white-space:pre-"
    "wrap}</style>"
    "<h1>Synapse LIE: development diagnostics</h1><p id=status>No inference "
    "backend connected. Unknown is not zero.</p>"
    "<pre id=view>Connecting...</pre><script>const history=[];async function "
    "poll(){try{"
    "const r=await fetch('/actuator/llm');if(!r.ok)throw Error('HTTP "
    "'+r.status);const s=await r.json();"
    "document.getElementById('status').textContent=s.ready?'Model loaded. See "
    "engine ownership and capability limits below.':'No inference backend "
    "connected. Unknown is not zero.';"
    "history.push({at:new "
    "Date().toISOString(),state:s});if(history.length>30)history.shift();"
    "document.getElementById('view').textContent=JSON.stringify(history["
    "history.length-1],null,2);"
    "}catch(e){document.getElementById('view').textContent='Unavailable: "
    "'+e.message;}setTimeout(poll,2000);}poll();</script></html>";
static const char *worker_state(lie_worker_state state) {
    switch (state) {
        case LIE_LOADING:return "LOADING"; case LIE_READY:return "READY";
        case LIE_FAILED:return "FAILED"; case LIE_STOPPING:return "STOPPING";
        case LIE_STOPPED:return "STOPPED";
    }
    return "UNKNOWN";
}
static json_object *backend_json(server *s) {
    if (!s->worker) return NULL;
    lie_worker_info info; lie_worker_snapshot(s->worker,&info);
    json_object *b=json_object_new_object();
    json_object_object_add(b,"engine",json_object_new_string(lie_backend_name()));
    json_object_object_add(b,"source_pin",json_object_new_string(lie_backend_source_pin()));
    json_object_object_add(b,"build_id",json_object_new_string(LIE_BUILD_ID));
    json_object_object_add(b,"ownership",json_object_new_string(lie_backend_ownership()));
    json_object_object_add(b,"dense_sampling",json_object_new_string(lie_backend_dense_sampling()));
    json_object_object_add(b,"state",json_object_new_string(worker_state(info.state)));
    json_object_object_add(b,"model",json_object_new_string(s->model_id));
    json_object_object_add(b,"synthetic",json_object_new_boolean(lie_backend_is_synthetic()));
    json_object_object_add(b,"hardware_qualified",json_object_new_boolean(false));
    json_object_object_add(b,"native_batching",json_object_new_boolean(info.model.native_batch_capacity>1));
    json_object_object_add(b,"native_batch_capacity",json_object_new_int64(info.model.native_batch_capacity));
    json_object_object_add(b,"tools",json_object_new_boolean(true));
    json_object_object_add(b,"tool_streaming",json_object_new_string("buffered-complete-turn"));
    json_object_object_add(b,"context_tokens",json_object_new_int64(info.model.context_tokens));
    json_object_object_add(b,"rope_scaling",json_object_new_string(lie_rope_profile_name(info.rope_profile)));
    json_object_object_add(b, "max_output_tokens",
                           json_object_new_int64(output_policy_limit(s)));
    json_object_object_add(b,"max_request_bytes",json_object_new_int64(LIE_CHAT_BODY_BYTES));
    json_object_object_add(b,"max_messages",json_object_new_int64(LIE_CHAT_MAX_MESSAGES));
    json_object_object_add(b,"vision",json_object_new_boolean(info.vision.max_images!=0));
    json_object_object_add(b,"max_images",json_object_new_int64(info.vision.max_images));
    json_object_object_add(b,"mtp",json_object_new_boolean(info.model.speculative_supported!=0));
    json_object_object_add(b,"max_decode_output_tokens",json_object_new_int64(info.model.speculative_supported?info.mtp.max_output_tokens:1));
    json_object_object_add(b,"snapshot_restore",json_object_new_boolean(false));
    json_object_object_add(b,"prefix_state",json_object_new_boolean(lie_backend_prefix_state_supported()&&(!info.model.speculative_supported||info.mtp.prefix_state_supported)&&(!info.vision.max_images||info.vision.prefix_state_supported)));
    json_object_object_add(b,"state_format",json_object_new_string(lie_backend_state_format()));
    lie_steering_model_info steering={.abi_version=LIE_STEERING_MODEL_ABI,.struct_bytes=sizeof(steering)};
    if(lie_worker_steering_snapshot(s->worker,&steering,NULL)==LIE_OK){
        json_object *direction=json_object_new_object();char file[65]={0},scope[65]={0};
        if(steering.admitted)for(unsigned k=0;k<32;++k){
            snprintf(file+2*k,3,"%02x",steering.bank.file_sha256[k]);
            snprintf(scope+2*k,3,"%02x",steering.bank.scope_sha256[k]);}
        json_object_object_add(direction,"admitted",json_object_new_boolean(steering.admitted));
        json_object_object_add(direction,"ffn",json_object_new_double(steering.defaults.ffn));
        json_object_object_add(direction,"attention",json_object_new_double(steering.defaults.attention));
        json_object_object_add(direction,"host_vector_bytes",json_object_new_uint64(steering.bank.bytes));
        json_object_object_add(direction,"device_vector_bytes",json_object_new_uint64(steering.device_vector_bytes));
        json_object_object_add(direction,"bank_file_sha256",json_object_new_string(file));
        json_object_object_add(direction,"bank_scope_sha256",json_object_new_string(scope));
        json_object_object_add(direction,"prefix_state_supported",json_object_new_boolean(steering.prefix_state_supported));
        json_object_object_add(direction,"scope",json_object_new_string("model_admission_vector_data_excludes_allocator_overhead_and_workspaces"));
        json_object_object_add(b,"steering",direction);
    }
    json_object_object_add(b,"error",info.error[0]?json_object_new_string(info.error):NULL);
    return b;
}
static json_object *executor_json(const lie_worker_info *i) {
    json_object *o=json_object_new_object();
    json_object_object_add(o,"scope",json_object_new_string("owner_dispatch_intervals"));
    json_object_object_add(o,"phase",json_object_new_string(i->executor_phase==LIE_EXECUTOR_PREFILL?"prefill":
                                                         i->executor_phase==LIE_EXECUTOR_DECODE?"decode":
                                                         i->executor_phase==LIE_EXECUTOR_CAPTURE?"capture":
                                                         i->executor_phase==LIE_EXECUTOR_RESTORE?"restore":"none"));
    json_object_object_add(o,"prefill_started",json_object_new_uint64(i->prefill_started));
    json_object_object_add(o,"prefill_returned",json_object_new_uint64(i->prefill_returned));
    json_object_object_add(o,"decode_started",json_object_new_uint64(i->decode_started));
    json_object_object_add(o,"decode_returned",json_object_new_uint64(i->decode_returned));
    json_object_object_add(o,"mtp_drafted_tokens",json_object_new_uint64(i->mtp_drafted));
    json_object_object_add(o,"mtp_accepted_tokens",json_object_new_uint64(i->mtp_accepted));
    json_object_object_add(o,"decode_batches",json_object_new_uint64(i->decode_batches));
    json_object_object_add(o,"decode_batch_rows",json_object_new_uint64(i->decode_batch_rows));
    json_object_object_add(o,"decode_single_calls",json_object_new_uint64(i->decode_single_calls));
    json_object_object_add(o,"cancel_during_prefill",json_object_new_uint64(i->cancel_during_prefill));
    json_object_object_add(o,"cancel_during_decode",json_object_new_uint64(i->cancel_during_decode));
    return o;
}
static json_object *prefix_cache_json(const lie_prefix_cache_info *i,const lie_store_info *ssd,const lie_cache_policy *p) {
    json_object *o=json_object_new_object();
    json_object_object_add(o,"kind",json_object_new_string("ram-prefix-checkpoints"));
    json_object_object_add(o,"enabled",json_object_new_boolean(i->budget_bytes!=0));
    json_object_object_add(o,"ssd_enabled",json_object_new_boolean(ssd->enabled));
    json_object_object_add(o,"retention_policy",json_object_new_string(i->utility_policy?"ds4-time-token-byte-utility-v1":"lru"));
    json_object_object_add(o,"checkpoint_compression",json_object_new_boolean(i->compression_enabled));
    json_object_object_add(o,"checkpoint_codec",json_object_new_string(lie_state_compression_codec()));
    json_object *policy=json_object_new_object();
    json_object_object_add(policy,"kind",json_object_new_string(p->enabled?"ds4":"legacy"));
    json_object_object_add(policy,"text_prefix",json_object_new_boolean(p->text_prefix));
    json_object_object_add(policy,"capture_finish",json_object_new_boolean(p->capture_finish));
#define POLICY_FIELD(name) json_object_object_add(policy,#name,json_object_new_uint64(p->name))
    POLICY_FIELD(min_tokens);POLICY_FIELD(cold_max_tokens);POLICY_FIELD(continued_interval_tokens);
    POLICY_FIELD(boundary_trim_tokens);POLICY_FIELD(boundary_align_tokens);
#undef POLICY_FIELD
    json_object_object_add(o,"checkpoint_policy",policy);
    json_object *disk=json_object_new_object();
    json_object_object_add(disk,"enabled",json_object_new_boolean(ssd->enabled));
    json_object_object_add(disk,"retention_policy",json_object_new_string(ssd->utility_policy?"ds4-time-token-byte-utility-v1":"lru"));
    json_object_object_add(disk,"checkpoint_compression",json_object_new_boolean(ssd->compression_enabled));
    json_object_object_add(disk,"checkpoint_codec",json_object_new_string(lie_state_compression_codec()));
#define SSD_FIELD(name) json_object_object_add(disk,#name,json_object_new_uint64(ssd->name))
    SSD_FIELD(quota_bytes);SSD_FIELD(disk_bytes);SSD_FIELD(allocated_bytes);SSD_FIELD(staging_budget_bytes);
    SSD_FIELD(index_bytes);SSD_FIELD(index_budget_bytes);
    SSD_FIELD(staging_bytes);SSD_FIELD(peak_staging_bytes);SSD_FIELD(entries);SSD_FIELD(pending);
    SSD_FIELD(lookups);SSD_FIELD(hits);SSD_FIELD(misses);SSD_FIELD(writes);SSD_FIELD(evictions);SSD_FIELD(skipped);
    SSD_FIELD(errors);SSD_FIELD(cancelled);SSD_FIELD(read_bytes);SSD_FIELD(written_bytes);SSD_FIELD(read_ns);SSD_FIELD(write_ns);
#undef SSD_FIELD
    json_object_object_add(o,"ssd",disk);
    json_object_object_add(o,"accounting",json_object_new_string("payload, descriptors and metadata; index separately bounded; excludes allocator/driver overhead"));
#define CACHE_FIELD(name) json_object_object_add(o,#name,json_object_new_uint64(i->name))
    CACHE_FIELD(budget_bytes);CACHE_FIELD(retained_bytes);CACHE_FIELD(peak_retained_bytes);
    CACHE_FIELD(index_bytes);CACHE_FIELD(index_budget_bytes);
    CACHE_FIELD(lookups);CACHE_FIELD(hits);CACHE_FIELD(misses);CACHE_FIELD(reused_tokens);
    CACHE_FIELD(captures);CACHE_FIELD(evictions);CACHE_FIELD(skipped);CACHE_FIELD(entries);
    CACHE_FIELD(expanded_bytes);CACHE_FIELD(compression_attempts);CACHE_FIELD(compressed_captures);
#undef CACHE_FIELD
    return o;
}
/* Only the core owns timing and rate arithmetic. Wall time here throttles
 * printing; it never contributes to a throughput numerator or denominator. */
static void publish_throughput(server *s, const lie_throughput_info *info, bool force) {
    (void)lie_gauge_set(s->metrics,s->preparation_scope,info->prefill.scope==LIE_TIMING_PREPARED_PHASES);
    (void)lie_gauge_set(s->metrics,s->preparation_active,info->prefill.active);
    const lie_phase_throughput *phase[]={&info->prefill,&info->decode};
    const lie_phase_throughput *seen[]={&s->throughput_seen.prefill,&s->throughput_seen.decode};
    uint64_t now=s->debug_timings?lie_monotonic_ns():0;
    bool print=s->debug_timings&&(force||!s->debug_last_ns||
        (now>=s->debug_last_ns&&now-s->debug_last_ns>=UINT64_C(1000000000)));
    bool printed=false;
    for(unsigned n=0;n<2;++n){
        const lie_phase_throughput *p=phase[n]; double mean=0,chunk=0;
        bool mean_valid=lie_throughput_rate(p,false,&mean);
        bool chunk_valid=lie_throughput_rate(p,true,&chunk);
        if(p->tokens>seen[n]->tokens)
            (void)lie_counter_add(s->metrics,s->phase_tokens[n],(double)(p->tokens-seen[n]->tokens));
        if(p->duration_ns>seen[n]->duration_ns)
            (void)lie_counter_add(s->metrics,s->phase_duration[n],(double)(p->duration_ns-seen[n]->duration_ns)/1e9);
        if(mean_valid)(void)lie_gauge_set(s->metrics,s->phase_mean[n],mean);
        else (void)lie_gauge_unset(s->metrics,s->phase_mean[n]);
        if(chunk_valid)(void)lie_gauge_set(s->metrics,s->phase_chunk[n],chunk);
        else (void)lie_gauge_unset(s->metrics,s->phase_chunk[n]);
        if(print&&p->calls!=s->debug_calls[n]){
            char current[64]="n/a",average[64]="n/a";
            if(chunk_valid)snprintf(current,sizeof(current),"%.2f t/s",chunk);
            if(mean_valid)snprintf(average,sizeof(average),"%.2f t/s",mean);
            printf("LIE %s: chunk %s | avg %s | tokens %llu | calls %llu | time %.3f s | failures %llu",
                n?"decode":"prefill",current,average,(unsigned long long)p->tokens,
                (unsigned long long)p->calls,(double)p->duration_ns/1e9,(unsigned long long)p->failed_calls);
            if(!n)printf(" | cached %llu%s",(unsigned long long)info->cached_tokens,
                info->cache_count_valid?"":" (invalid count)");
            if(p->scope==LIE_TIMING_PREPARED_PHASES)
                printf(" | preparation + prefill interval union | active %u; avg since core creation\n",p->active);
            else puts(" | executor time; avg since core creation");
            s->debug_calls[n]=p->calls;printed=true;
        }
    }
    s->throughput_seen=*info;
    if(printed){s->debug_last_ns=now;fflush(stdout);}
}
static bool read_throughput(server *s,lie_throughput_info *info){
    lie_throughput_info_init(info);
    return s->worker&&lie_core_throughput_snapshot(s->worker,info,NULL)==LIE_OK;
}
static void publish_preparation(server *s,const lie_preparation_info *i,bool force){
    (void)lie_gauge_set(s->metrics,s->preparation_available,i->available);
    (void)lie_gauge_set(s->metrics,s->preparation_valid,i->available&&i->timing_valid);
    (void)lie_gauge_set(s->metrics,s->preparation_io,i->io_outstanding);
    (void)lie_gauge_set(s->metrics,s->preparation_tickets,i->tickets);
    const lie_preparation_info *old=&s->preparation_seen;
    uint64_t bytes[]={i->prepared_bytes,i->consumed_bytes,i->discarded_bytes,i->read_bytes};
    uint64_t seen[]={old->prepared_bytes,old->consumed_bytes,old->discarded_bytes,old->read_bytes};
    uint64_t memory[]={i->owned_bytes,i->staged_bytes,i->reader_owned_bytes,i->reader_output_bytes};
    for(unsigned k=0;k<4;++k){
        if(bytes[k]>seen[k])(void)lie_counter_add(s->metrics,s->preparation_bytes[k],(double)(bytes[k]-seen[k]));
        (void)lie_gauge_set(s->metrics,s->preparation_memory[k],(double)memory[k]);
    }
    if(i->observed_wait_ns>old->observed_wait_ns)
        (void)lie_counter_add(s->metrics,s->preparation_wait,(double)(i->observed_wait_ns-old->observed_wait_ns)/1e9);
    uint64_t now=(s->debug_timings||s->debug_pipeline)?lie_monotonic_ns():0;
    if(i->available&&(s->debug_timings||s->debug_pipeline)&&
       (i->submitted!=old->submitted||i->io_outstanding!=old->io_outstanding||force)&&
       (force||!s->preparation_last_ns||now-s->preparation_last_ns>=UINT64_C(1000000000))){
        printf("LIE preparation: reads pending %u | tickets %u | prepared %llu B | consumed %llu B | discarded %llu B | observed read wait sum %.6f s | plan/stage/reader memory %llu/%llu/%llu B | %s; wait includes owner delay and may overlap compute\n",
            i->io_outstanding,i->tickets,(unsigned long long)i->prepared_bytes,(unsigned long long)i->consumed_bytes,
            (unsigned long long)i->discarded_bytes,(double)i->observed_wait_ns/1e9,(unsigned long long)i->owned_bytes,
            (unsigned long long)i->staged_bytes,(unsigned long long)i->reader_owned_bytes,i->timing_valid?"valid":"invalid counters");
        s->preparation_last_ns=now;fflush(stdout);
    }
    s->preparation_seen=*i;
}
static json_object *preparation_json(const lie_preparation_info *i){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"available",json_object_new_boolean(i->available));
    json_object_object_add(j,"timing_valid",json_object_new_boolean(i->available&&i->timing_valid));
    json_object_object_add(j,"wait_scope",json_object_new_string("sum_submit_to_completion_observed; includes_owner_delay; overlaps_compute"));
    json_object_object_add(j,"memory_scope",json_object_new_string("plan+stage+reader allocations; reader_output borrows stage; excludes stacks and allocator/driver overhead"));
#define PREPARATION_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(i->name))
    PREPARATION_FIELD(tickets);PREPARATION_FIELD(io_outstanding);PREPARATION_FIELD(owned_bytes);
    PREPARATION_FIELD(peak_owned_bytes);PREPARATION_FIELD(staged_bytes);PREPARATION_FIELD(peak_staged_bytes);
    PREPARATION_FIELD(reader_owned_bytes);PREPARATION_FIELD(reader_output_bytes);
    PREPARATION_FIELD(submitted);PREPARATION_FIELD(bound);PREPARATION_FIELD(consumed);PREPARATION_FIELD(discarded);
    PREPARATION_FIELD(io_failures);PREPARATION_FIELD(prepared_bytes);PREPARATION_FIELD(consumed_bytes);
    PREPARATION_FIELD(discarded_bytes);PREPARATION_FIELD(observed_wait_ns);
    PREPARATION_FIELD(read_calls);PREPARATION_FIELD(read_bytes);PREPARATION_FIELD(cache_hits);
#undef PREPARATION_FIELD
    return j;
}
static void update_throughput(server *s,bool force){
    lie_throughput_info info;
    if(read_throughput(s,&info))publish_throughput(s,&info,force);
    lie_preparation_info preparation;lie_preparation_info_init(&preparation);
    if(s->worker&&lie_core_preparation_snapshot(s->worker,&preparation,NULL)==LIE_OK)
        publish_preparation(s,&preparation,force);
    lie_loop_info loops;lie_loop_info_init(&loops);
    if(s->worker&&lie_core_loop_snapshot(s->worker,&loops,NULL)==LIE_OK)publish_loops(s,&loops);
    lie_completion_info completions;lie_completion_info_init(&completions);
    if(s->worker&&lie_core_completion_snapshot(s->worker,&completions,NULL)==LIE_OK)
        publish_completions(s,&completions);
    if(s->diagnostics_enabled&&s->worker){
        lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
        if(lie_core_diagnostics_snapshot(s->worker,&diagnostics,NULL)==LIE_OK)
            publish_diagnostics(s,&diagnostics,force);
    }
}
static json_object *phase_throughput_json(const lie_phase_throughput *p){
    json_object *j=json_object_new_object();
#define PHASE_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(p->name))
    PHASE_FIELD(calls);PHASE_FIELD(tokens);PHASE_FIELD(duration_ns);PHASE_FIELD(failed_calls);
    PHASE_FIELD(chunk_calls);PHASE_FIELD(chunk_tokens);PHASE_FIELD(chunk_ns);
    PHASE_FIELD(active);
#undef PHASE_FIELD
    json_object_object_add(j,"valid",json_object_new_boolean(p->valid));
    json_object_object_add(j,"scope",json_object_new_string(p->scope==LIE_TIMING_PREPARED_PHASES?
        "prepared_phase_union":"completed_executor_calls"));
    double rate;
    json_object_object_add(j,"instant_tokens_per_second",lie_throughput_rate(p,true,&rate)?json_object_new_double(rate):NULL);
    json_object_object_add(j,"mean_tokens_per_second",lie_throughput_rate(p,false,&rate)?json_object_new_double(rate):NULL);
    return j;
}
static json_object *throughput_json(const lie_throughput_info *info){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"scope",json_object_new_string(info->prefill.scope==LIE_TIMING_PREPARED_PHASES?
        "per_phase":"completed_executor_calls"));
    json_object_object_add(j,"mean_scope",json_object_new_string("core_lifetime"));
    json_object_object_add(j,"instant_scope",json_object_new_string("current_one_second_service_chunk"));
    json_object_object_add(j,"prefill",phase_throughput_json(&info->prefill));
    json_object_object_add(j,"decode",phase_throughput_json(&info->decode));
    json_object_object_add(j,"cached_tokens",json_object_new_uint64(info->cached_tokens));
    json_object_object_add(j,"cache_count_valid",json_object_new_boolean(info->cache_count_valid));
    return j;
}
static const char *const pipeline_phase_names[]={"owner.other", "poll.active", "poll.idle",
    "decode.gap", "gap.other_service", "output.blocked", "cache.restore", "cache.capture"};
static const char *const diagnostic_buckets[]={"1-32", "33-128", "129-512", "513+"};
static const char *const diagnostic_shapes[]={"full_chunk","remainder"};
static const char *const completion_kinds[]={"empty_open","empty_closed","empty_no_reasoning","stop_token_known","stop_token_unknown","whitespace_only"};
static const char *completion_finish(lie_job_finish f){
    const char *names[]={"none","stop","length","cancel","invalid","backend"};
    return f>=LIE_FINISH_NONE&&f<=LIE_FINISH_BACKEND?names[f]:"unknown";
}
static void completion_counts(const lie_completion_info *i,uint64_t v[6]){
    v[0]=i->empty_open;v[1]=i->empty_closed;v[2]=i->empty_no_reasoning;
    v[3]=i->stop_token_known;v[4]=i->stop_token_unknown;
    v[5]=i->whitespace_only;
}
static void publish_completions(server *s,const lie_completion_info *i){
    uint64_t v[6],old[6];completion_counts(i,v);completion_counts(&s->completions_seen,old);
    for(unsigned k=0;k<6;++k)if(v[k]>old[k])
        (void)lie_counter_add(s->metrics,s->completion_counters[k],(double)(v[k]-old[k]));
    if(s->debug_completions&&i->retired_jobs!=s->completions_seen.retired_jobs){
        const lie_job_completion_info *r=&i->last;char token[32]="unavailable";
        if(r->terminal_token>=0)snprintf(token,sizeof(token),"%d",r->terminal_token);
        printf("LIE completion: job %llu | finish %s | output %u | reasoning %u (%s) | close marker %s | pending close bytes %u | answer %s | stop string %s | terminal token %s | retired total %llu; latest snapshot\n",
            (unsigned long long)r->job_id,completion_finish(r->finish),r->output_tokens,r->reasoning_tokens,
            r->reasoning_open?"open":r->thinking?"closed":"disabled",r->close_seen?"seen":"not seen",
            r->pending_close_bytes,r->answer_whitespace_only?"whitespace-only":r->has_answer?"present":"empty",r->stop_string?"matched":"none",token,
            (unsigned long long)i->retired_jobs);fflush(stdout);
    }
    s->completions_seen=*i;
}
static json_object *completions_json(const lie_completion_info *i){
    json_object *j=json_object_new_object();uint64_t values[6];completion_counts(i,values);
    json_object_object_add(j,"retired_jobs",json_object_new_uint64(i->retired_jobs));
    for(unsigned k=0;k<6;++k)json_object_object_add(j,completion_kinds[k],json_object_new_uint64(values[k]));
    json_object *last=NULL;
    if(i->last.retired){
        const lie_job_completion_info *r=&i->last;last=json_object_new_object();
        json_object_object_add(last,"finish",json_object_new_string(completion_finish(r->finish)));
#define COMPLETE_UINT(name) json_object_object_add(last,#name,json_object_new_uint64(r->name))
        COMPLETE_UINT(job_id);COMPLETE_UINT(output_tokens);COMPLETE_UINT(reasoning_tokens);COMPLETE_UINT(pending_close_bytes);
#undef COMPLETE_UINT
#define COMPLETE_BOOL(name) json_object_object_add(last,#name,json_object_new_boolean(r->name))
        COMPLETE_BOOL(thinking);COMPLETE_BOOL(reasoning_open);COMPLETE_BOOL(close_seen);COMPLETE_BOOL(has_answer);COMPLETE_BOOL(stop_string);
        COMPLETE_BOOL(answer_whitespace_only);
#undef COMPLETE_BOOL
        json_object_object_add(last,"terminal_token",r->terminal_token>=0?json_object_new_int(r->terminal_token):NULL);
    }
    json_object_object_add(j,"last",last);return j;
}
static const char *loop_mode_name(lie_loop_mode mode){
    return mode==LIE_LOOP_OFF?"off":mode==LIE_LOOP_STOP?"stop":"report";
}
static void loop_values(const lie_loop_info *i,uint64_t v[6]){
    v[0]=i->observed_tokens;v[1]=i->detected_jobs;v[2]=i->episodes;
    v[3]=i->stopped_jobs;v[4]=i->reasoning_episodes;v[5]=i->answer_episodes;
}
static void publish_loops(server *s,const lie_loop_info *i){
    uint64_t v[6],old[6];loop_values(i,v);loop_values(&s->loops_seen,old);
    for(unsigned k=0;k<6;++k)if(v[k]>old[k])
        (void)lie_counter_add(s->metrics,s->loop_counters[k],(double)(v[k]-old[k]));
    uint64_t last[]={i->last.period_tokens,i->last.repetitions,i->last.end_offset-i->last.start_offset};
    for(unsigned k=0;k<3;++k){
        if(i->episodes)(void)lie_gauge_set(s->metrics,s->loop_last[k],(double)last[k]);
        else (void)lie_gauge_unset(s->metrics,s->loop_last[k]);
    }
    if(s->debug_loops&&(i->episodes!=s->loops_seen.episodes||i->stopped_jobs!=s->loops_seen.stopped_jobs)){
        printf("LIE token loop: job %llu | %s | period %u tokens | repetitions %u | span %llu tokens | output offsets %llu..%llu | detected at %llu | action %s | total episodes %llu; exact repetition, not a correctness verdict\n",
            (unsigned long long)i->last_job_id,i->last.reasoning?"reasoning":"answer",
            i->last.period_tokens,i->last.repetitions,(unsigned long long)last[2],
            (unsigned long long)i->last.start_offset,(unsigned long long)i->last.end_offset,
            (unsigned long long)i->last.detected_at,i->last.stopped?"cancelled":loop_mode_name(i->last_mode),
            (unsigned long long)i->episodes);
        fflush(stdout);
    }
    s->loops_seen=*i;
}
static json_object *loops_json(const lie_loop_info *i){
    json_object *j=json_object_new_object(),*policy=json_object_new_object(),*last=NULL;
    json_object_object_add(j,"scope",json_object_new_string("exact consecutive accepted output token IDs; suspected repetition, not a correctness verdict"));
    json_object_object_add(policy,"mode",json_object_new_string(loop_mode_name(i->policy.mode)));
    json_object_object_add(policy,"max_period",json_object_new_int64(i->policy.max_period));
    json_object_object_add(policy,"min_repetitions",json_object_new_int64(i->policy.min_repetitions));
    json_object_object_add(policy,"min_tokens",json_object_new_int64(i->policy.min_tokens));
    json_object_object_add(j,"policy",policy);
#define LOOP_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(i->name))
    LOOP_FIELD(observed_tokens);LOOP_FIELD(detected_jobs);LOOP_FIELD(episodes);
    LOOP_FIELD(stopped_jobs);LOOP_FIELD(reasoning_episodes);LOOP_FIELD(answer_episodes);
#undef LOOP_FIELD
    if(i->episodes){
        last=json_object_new_object();
        json_object_object_add(last,"job_id",json_object_new_uint64(i->last_job_id));
        json_object_object_add(last,"mode",json_object_new_string(loop_mode_name(i->last_mode)));
        json_object_object_add(last,"phase",json_object_new_string(i->last.reasoning?"reasoning":"answer"));
#define LOOP_LAST(name) json_object_object_add(last,#name,json_object_new_uint64(i->last.name))
        LOOP_LAST(start_offset);LOOP_LAST(detected_at);LOOP_LAST(end_offset);
        LOOP_LAST(period_tokens);LOOP_LAST(repetitions);
#undef LOOP_LAST
        json_object_object_add(last,"active_suffix",json_object_new_boolean(i->last.active));
        json_object_object_add(last,"stopped",json_object_new_boolean(i->last.stopped));
    }
    json_object_object_add(j,"last",last);return j;
}
static void diagnostic_times(const lie_diagnostics_info *d,uint64_t values[8]){
    values[0]=d->owner_other_ns;values[1]=d->poll_active_ns;values[2]=d->poll_idle_ns;
    values[3]=d->decode_gap_ns;values[4]=d->gap_other_service_ns;values[5]=d->blocked_ns;
    values[6]=d->restore.duration_ns;values[7]=d->capture.duration_ns;
}
static void publish_diagnostics(server *s,const lie_diagnostics_info *d,bool force){
    uint64_t values[8],seen[8];diagnostic_times(d,values);diagnostic_times(&s->diagnostics_seen,seen);
    (void)lie_gauge_set(s->metrics,s->diagnostic_enabled,d->enabled?1:0);
    (void)lie_gauge_set(s->metrics,s->diagnostic_valid,d->valid?1:0);
    for(unsigned i=0;i<8;++i)if(values[i]>seen[i])
        (void)lie_counter_add(s->metrics,s->diagnostic_time[i],(double)(values[i]-seen[i])/1e9);
    for(unsigned i=0;i<4;++i){
        const lie_phase_throughput *p=&d->prefill_sizes[i],*old=&s->diagnostics_seen.prefill_sizes[i];
        uint64_t v[]={p->calls,p->tokens,p->duration_ns},o[]={old->calls,old->tokens,old->duration_ns};
        for(unsigned k=0;k<3;++k)if(v[k]>o[k])
            (void)lie_counter_add(s->metrics,s->diagnostic_bucket[i][k],(double)(v[k]-o[k])/(k==2?1e9:1));
    }
    for(unsigned i=0;i<2;++i){
        const lie_phase_throughput *p=&d->prefill_shapes[i],*old=&s->diagnostics_seen.prefill_shapes[i];
        uint64_t v[]={p->calls,p->tokens,p->duration_ns},o[]={old->calls,old->tokens,old->duration_ns};
        for(unsigned k=0;k<3;++k)if(v[k]>o[k])
            (void)lie_counter_add(s->metrics,s->diagnostic_shape[i][k],(double)(v[k]-o[k])/(k==2?1e9:1));
    }
    uint64_t now=s->debug_pipeline?lie_monotonic_ns():0,calls=d->prefill.calls+d->decode.calls;
    if(s->debug_pipeline&&d->enabled&&calls!=s->pipeline_calls&&
       (force||!s->pipeline_last_ns||now-s->pipeline_last_ns>=UINT64_C(1000000000))){
        printf("LIE pipeline: owner other %.6f s | active wait %.6f s | decode gaps %.6f s (other executor %.6f s) | output blocked %.6f s | restore %.6f s | checkpoint %.6f s | %s; gaps/blocking overlap\n",
            (double)values[0]/1e9,(double)values[1]/1e9,(double)values[3]/1e9,
            (double)values[4]/1e9,(double)values[5]/1e9,(double)values[6]/1e9,(double)values[7]/1e9,d->valid?"enabled-interval totals":"INVALID timing");
        printf("LIE prefill detail: job %llu | last %u new tokens after %u context tokens | reused %u | selected chunk %u\n",
            (unsigned long long)d->last_prefill_job,d->last_prefill_tokens,d->last_prefill_context,d->last_prefill_cached,d->last_prefill_chunk);
        for(unsigned i=0;i<4;++i){const lie_phase_throughput *p=&d->prefill_sizes[i];double rate=0;
            if(lie_throughput_rate(p,false,&rate))printf("LIE prefill size %s: %llu calls | %llu tokens | %.6f s | avg %.2f t/s\n",
                diagnostic_buckets[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
        for(unsigned i=0;i<2;++i){const lie_phase_throughput *p=&d->prefill_shapes[i];double rate=0;
            if(lie_throughput_rate(p,false,&rate))printf("LIE prefill %s: %llu calls | %llu tokens | %.6f s | avg %.2f t/s\n",
                diagnostic_shapes[i],(unsigned long long)p->calls,(unsigned long long)p->tokens,(double)p->duration_ns/1e9,rate);}
        s->pipeline_last_ns=now;s->pipeline_calls=calls;fflush(stdout);
    }
    s->diagnostics_seen=*d;
}
static json_object *diagnostics_json(const lie_diagnostics_info *d){
    json_object *j=json_object_new_object();
    json_object_object_add(j,"scope",json_object_new_string("enabled_intervals; completed calls and owner turns; per-job gaps and blocked intervals overlap"));
    json_object_object_add(j,"enabled",json_object_new_boolean(d->enabled));
    json_object_object_add(j,"valid",json_object_new_boolean(d->valid));
#define DIAG_FIELD(name) json_object_object_add(j,#name,json_object_new_uint64(d->name))
    DIAG_FIELD(owner_turns);DIAG_FIELD(owner_ns);DIAG_FIELD(owner_other_ns);
    DIAG_FIELD(poll_active_ns);DIAG_FIELD(poll_idle_ns);
    DIAG_FIELD(decode_gaps);DIAG_FIELD(decode_gap_ns);DIAG_FIELD(gap_other_service_ns);
    DIAG_FIELD(blocked_intervals);DIAG_FIELD(blocked_ns);
    DIAG_FIELD(last_prefill_tokens);DIAG_FIELD(last_prefill_context);
    DIAG_FIELD(last_prefill_cached);DIAG_FIELD(last_prefill_chunk);
    DIAG_FIELD(last_prefill_job);
#undef DIAG_FIELD
    json_object_object_add(j,"prefill",phase_throughput_json(&d->prefill));
    json_object_object_add(j,"decode",phase_throughput_json(&d->decode));
    json_object_object_add(j,"restore",phase_throughput_json(&d->restore));
    json_object_object_add(j,"capture",phase_throughput_json(&d->capture));
    json_object *sizes=json_object_new_object();
    for(unsigned i=0;i<4;++i)json_object_object_add(sizes,diagnostic_buckets[i],phase_throughput_json(&d->prefill_sizes[i]));
    json_object_object_add(j,"prefill_sizes",sizes);
    json_object *shapes=json_object_new_object();
    for(unsigned i=0;i<2;++i)json_object_object_add(shapes,diagnostic_shapes[i],phase_throughput_json(&d->prefill_shapes[i]));
    json_object_object_add(j,"prefill_shapes",shapes);return j;
}
static char *llm_json(server *s) {
    json_object *j=json_object_new_object();
    json_object_object_add(j,"schema",json_object_new_string("synapse-lie.llm.v1"));
    json_object_object_add(j,"ready",json_object_new_boolean(backend_ready(s)));
    json_object_object_add(j,"backend",backend_json(s));
    json_object *scheduler=NULL;
    if (s->worker) {
        lie_worker_info info; lie_worker_snapshot(s->worker,&info);
        json_object_object_add(j,"cache",prefix_cache_json(&info.cache,&info.ssd,&info.cache_policy));
        scheduler=json_object_new_object();
        json_object_object_add(scheduler,"mode",json_object_new_string("single-owner-reactive-ready-batch"));
        json_object_object_add(scheduler,"queued",json_object_new_int(info.queued));
        json_object_object_add(scheduler,"active",json_object_new_int(info.active));
        json_object_object_add(scheduler,"output_blocked",json_object_new_int(info.output_blocked));
        json_object_object_add(scheduler,"executor",executor_json(&info));
        json_object_object_add(scheduler,"max_active",json_object_new_int(s->max_active));
        json_object_object_add(scheduler,"admission_capacity",json_object_new_int(LIE_WORKER_JOBS));
        json_object_object_add(scheduler,"generated_tokens",json_object_new_uint64(info.generated_tokens));
        json_object_object_add(
            scheduler, "reasoning_tokens",
            json_object_new_uint64(info.generated_reasoning_tokens));
        json_object_object_add(scheduler,"completed",json_object_new_uint64(info.completed_requests));
        json_object_object_add(scheduler,"cancelled",json_object_new_uint64(info.cancelled_requests));
        json_object_object_add(scheduler,"failed",json_object_new_uint64(info.failed_requests));
        json_object_object_add(scheduler,"output_validation_errors",json_object_new_uint64(info.output_validation_errors));
#define REASONING_FIELD(name) json_object_object_add(scheduler,#name,json_object_new_uint64(info.name))
        REASONING_FIELD(reasoning_only_stops); REASONING_FIELD(length_in_reasoning);
        REASONING_FIELD(length_in_answer); REASONING_FIELD(forced_reasoning_tokens);
#undef REASONING_FIELD
    }
    json_object_object_add(j,"scheduler",scheduler);
    if(!s->worker)json_object_object_add(j,"cache",NULL);
    lie_throughput_info throughput;
    if(read_throughput(s,&throughput)){
        publish_throughput(s,&throughput,false);
        json_object_object_add(j,"throughput",throughput_json(&throughput));
    }else json_object_object_add(j,"throughput",NULL);
    lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
    if(s->worker&&lie_core_diagnostics_snapshot(s->worker,&diagnostics,NULL)==LIE_OK){
        publish_diagnostics(s,&diagnostics,false);
        json_object_object_add(j,"diagnostics",diagnostics_json(&diagnostics));
    }else json_object_object_add(j,"diagnostics",NULL);
    lie_loop_info loops;lie_loop_info_init(&loops);
    if(s->worker&&lie_core_loop_snapshot(s->worker,&loops,NULL)==LIE_OK){
        publish_loops(s,&loops);json_object_object_add(j,"token_loops",loops_json(&loops));
    }else json_object_object_add(j,"token_loops",NULL);
    lie_completion_info completions;lie_completion_info_init(&completions);
    if(s->worker&&lie_core_completion_snapshot(s->worker,&completions,NULL)==LIE_OK){
        publish_completions(s,&completions);json_object_object_add(j,"completions",completions_json(&completions));
    }else json_object_object_add(j,"completions",NULL);
    lie_preparation_info preparation;lie_preparation_info_init(&preparation);
    if(s->worker&&lie_core_preparation_snapshot(s->worker,&preparation,NULL)==LIE_OK){
        publish_preparation(s,&preparation,false);
        json_object_object_add(j,"preparation",preparation_json(&preparation));
    }else json_object_object_add(j,"preparation",NULL);
    const char *unknown[]={"memory","speculation","latency"};
    for (size_t i=0;i<sizeof(unknown)/sizeof(*unknown);++i) json_object_object_add(j,unknown[i],NULL);
    return json_text(j);
}
static void prefill_control(connection *c) {
  if(c->parser.method!=HTTP_GET&&c->parser.method!=HTTP_POST){
    error_response(c,405,"method_not_allowed");return;
  }
  if(!c->owner->worker){error_response(c,503,"core_unavailable");return;}
  if(c->parser.method==HTTP_POST){
    bool valid=false;
    oj_node *unique=c->body_size<=1024?oj_parse(c->body,c->body_size):NULL;
    json_object *root=unique?lie_json_parse(c->body,c->body_size,&valid):NULL;
    oj_free(unique);json_object *value=NULL;
    valid=valid&&json_object_is_type(root,json_type_object)&&
      json_object_object_length(root)==1&&json_object_object_get_ex(root,"prefill_chunk",&value)&&
      json_object_is_type(value,json_type_int);
    uint64_t tokens=valid?json_object_get_uint64(value):0;
    valid=valid&&tokens>0&&tokens<=LIE_PREFILL_MAX_CHUNK;
    json_object_put(root);
    if(!valid){error_response(c,400,"invalid_prefill_chunk");return;}
    lie_error error={0};
    lie_status rc=lie_core_set_prefill_chunk(c->owner->worker,(uint32_t)tokens,&error);
    if(rc!=LIE_OK){
      error_detail(c,rc==LIE_RESOURCE_LIMIT?409:rc==LIE_INVALID?400:503,
        rc==LIE_RESOURCE_LIMIT?"prefill_capacity_exceeded":"prefill_change_refused",error.message);
      return;
    }
  }
  lie_prefill_info info;lie_prefill_info_init(&info);
  if(lie_core_prefill_snapshot(c->owner->worker,&info,NULL)!=LIE_OK){
    error_response(c,503,"prefill_unavailable");return;
  }
  json_object *body=json_object_new_object();
  json_object_object_add(body,"prefill_chunk",json_object_new_uint64(info.chunk_tokens));
  json_object_object_add(body,"prefill_capacity",json_object_new_uint64(info.capacity_tokens));
  json_object_object_add(body,"revision",json_object_new_uint64(info.revision));
  json_object_object_add(body,"applies_to",json_object_new_string("new_requests"));
  char *text=json_text(body);respond(c,200,JSON_TYPE,text);free(text);
}
static void route(connection *c) {
  server *s = c->owner;
  char *query = strchr(c->url, '?');
  if (query)
    *query++ = 0;
  if (!c->management) {
    if (!strcmp(c->url, "/v1/models") && c->parser.method == HTTP_GET &&
        !query) {
      json_object *j = json_object_new_object(),
                  *data = json_object_new_array();
      json_object_object_add(j, "object", json_object_new_string("list"));
      if (backend_ready(s)) {
        json_object *m = json_object_new_object();
        json_object_object_add(m, "id", json_object_new_string(s->model_id));
        json_object_object_add(m, "object", json_object_new_string("model"));
        json_object_object_add(m, "owned_by",
                               json_object_new_string(lie_backend_name()));
        lie_core_info info;
        lie_core_snapshot(s->worker, &info);
        json_object_object_add(m, "context_length",
                               json_object_new_uint64(info.model.context_tokens));
        json_object_object_add(
            m, "max_output_tokens",
            json_object_new_uint64(output_policy_limit(c->owner)));
        json_object_array_add(data, m);
      }
      json_object_object_add(j, "data", data);
      char *body = json_text(j);
      respond(c, 200, "application/json", body);
      free(body);
      return;
    }
    if (!strcmp(c->url, "/v1/chat/completions") &&
        c->parser.method == HTTP_POST && !query) {
      submit_chat(c);
      return;
    }
    if (!strcmp(c->url, "/v1/responses") && c->parser.method == HTTP_POST &&
        !query) {
      c->responses = true;
      submit_chat(c);
      return;
    }
    const char *prefix = NULL;
    bool responses = false;
    if (!strncmp(c->url, "/v1/responses/", 14)) {
      prefix = c->url + 14;
      responses = true;
    } else if (!strncmp(c->url, "/v1/chat/completions/", 21))
      prefix = c->url + 21;
    if (prefix) {
      char id[129];
      size_t n = strcspn(prefix, "/");
      if (!n || n >= sizeof(id)) {
        error_response(c, 404, "not_found");
        return;
      }
      memcpy(id, prefix, n);
      id[n] = 0;
      if (!decode_component(id)) {
        error_response(c, 400, "invalid_id");
        return;
      }
      stored_request *r = stored_find(s, id, responses);
      if (!r) {
        error_response(c, 404, "response_not_found");
        return;
      }
      const char *tail = prefix + n;
      if((!strcmp(tail,"/steering")||!strncmp(tail,"/steering/",10))&&!query&&(c->parser.method==HTTP_GET||c->parser.method==HTTP_POST)){
        unsigned choice=0;bool explicit_choice=tail[9]=='/';
        if(explicit_choice){const char *p=tail+10;
          if(!*p||(p[0]=='0'&&p[1])){error_response(c,400,"invalid_steering_choice");return;}
          for(;*p;++p){if(*p<'0'||*p>'9'||choice>LIE_CORE_JOBS/10){error_response(c,400,"invalid_steering_choice");return;}
            choice=choice*10+(unsigned)(*p-'0');if(choice>=LIE_CORE_JOBS){error_response(c,400,"invalid_steering_choice");return;}}
        }
        stored_steering(c,r,id,choice,explicit_choice);return;
      }
      if (!*tail && c->parser.method == HTTP_GET && (responses || !query)) {
        bool stream = false;
        int64_t after = -1;
        if (responses && !lie_response_retrieve_query(query, &stream, &after)) {
          error_response(c, 400, "invalid_retrieve_query");
          return;
        }
        if (stream) {
          c->record = lie_records_get(s->records, id, (int64_t)time(NULL));
          c->replay = true;
          c->responses = true;
          c->streaming = true;
          c->replay_after = after;
          lie_record_view v;
          lie_record_snapshot(c->record, &v);
          if (n >= sizeof(c->request_id)) {
            error_response(c, 400, "invalid_id");
            return;
          }
          memcpy(c->request_id, id, strlen(id) + 1);
          c->created = v.created;
          const lie_core_request *input = lie_record_input(c->record);
          c->buffer_tool_turn =
              input->chat.tool_count || input->tool_choice != LIE_TOOLS_AUTO ||
              (input->stop_count && input->generation.logprobs);
          c->wire_options = json_object_get(r->options);
          json_object_object_add(c->wire_options, "store",
                                 json_object_new_boolean(r->store));
          json_object_object_add(c->wire_options, "background",
                                 json_object_new_boolean(r->background));
          pump_replay(c);
          return;
        }
        char *body = json_text(stored_object(r));
        respond(c, body ? 200 : 409, "application/json", body);
        free(body);
        return;
      }
      if (!*tail && c->parser.method == HTTP_DELETE && !query) {
        lie_records_delete(s->records, id);
        json_object *j = json_object_new_object();
        json_object_object_add(j, "id", json_object_new_string(id));
        json_object_object_add(
            j, "object",
            json_object_new_string(responses ? "response.deleted"
                                             : "chat.completion.deleted"));
        json_object_object_add(j, "deleted", json_object_new_boolean(true));
        char *body = json_text(j);
        respond(c, 200, "application/json", body);
        free(body);
        return;
      }
      if (responses && !strcmp(tail, "/cancel") &&
          c->parser.method == HTTP_POST && !query) {
        if (!lie_record_cancel(r->record)) {
          error_response(c, 400, "response_not_background");
          return;
        }
        c->record = lie_records_get(s->records, id, (int64_t)time(NULL));
        c->await_cancel = true;
        lie_record_pump(r->record);
        pump_job(c);
        return;
      }
      if (((responses && !strcmp(tail, "/input_items")) ||
           (!responses && !strcmp(tail, "/messages"))) &&
          c->parser.method == HTTP_GET) {
        json_object *instructions = NULL;
        json_object_object_get_ex(r->options, "instructions", &instructions);
        json_object *items =
            responses ? lie_response_input_items(lie_record_input(r->record),
                                                 instructions ? 1 : 0)
                      : lie_chat_history_json(lie_record_input(r->record));
        if (!items) {
          error_response(c, 500, "history_unavailable");
          return;
        }
        if (!responses) {
          json_object *response = stored_object(r), *choices = NULL,
                      *choice = NULL, *message = NULL;
          if (json_object_object_get_ex(response, "choices", &choices) &&
              (choice = json_object_array_get_idx(choices, 0)) &&
              json_object_object_get_ex(choice, "message", &message))
            json_object_array_add(items, json_object_get(message));
          json_object_put(response);
        }
        for (size_t i = 0; i < json_object_array_length(items); ++i) {
          json_object *item = json_object_array_get_idx(items, i);
          char item_id[180];
          snprintf(item_id, sizeof(item_id), "msg_%s_%zu", id, i);
          json_object_object_add(item, "id", json_object_new_string(item_id));
        }
        char page_error[256];
        json_object *j = lie_wire_page(items, query, !responses, page_error);
        json_object_put(items);
        if (!j) {
          error_response(c, 400, page_error);
          return;
        }
        char *body = json_text(j);
        respond(c, 200, "application/json", body);
        free(body);
        return;
      }
      if (!responses && !*tail && c->parser.method == HTTP_POST && !query) {
        bool valid = false;
        json_object *j = lie_json_parse(c->body, c->body_size, &valid),
                    *metadata = NULL;
        if (!valid || !json_object_is_type(j, json_type_object) ||
            json_object_object_length(j) != 1 ||
            !json_object_object_get_ex(j, "metadata", &metadata) ||
            !json_object_is_type(metadata, json_type_object) ||
            json_object_object_length(metadata) > 16) {
          json_object_put(j);
          error_response(c, 400, "invalid_metadata");
          return;
        }
        bool ok = true;
        json_object_object_foreach(metadata, k, v) {
          if (strlen(k) > 64 || !lie_json_text(v) ||
              json_object_get_string_len(v) > 512)
            ok = false;
        }
        if (!ok) {
          json_object_put(j);
          error_response(c, 400, "invalid_metadata");
          return;
        }
        json_object_object_add(r->options, "metadata",
                               json_object_get(metadata));
        json_object_put(j);
        char *body = json_text(stored_object(r));
        respond(c, 200, "application/json", body);
        free(body);
        return;
      }
      error_response(c, 405, "method_not_allowed");
      return;
    }
    if (!strcmp(c->url, "/v1/chat/completions") &&
        c->parser.method == HTTP_GET) {
      json_object *items = json_object_new_array();
      for (stored_request *r = s->stored; r; r = r->next)
        if (!r->responses) {
          lie_record_view v;
          lie_record_snapshot(r->record, &v);
          if (stored_find(s, v.id, false)) {
            json_object *o = stored_object(r);
            if (o)
              json_object_array_add(items, o);
          }
        }
      json_object *ordered = json_object_new_array();
      size_t count = json_object_array_length(items);
      for (size_t i = 0; i < count; ++i)
        json_object_array_add(
            ordered,
            json_object_get(json_object_array_get_idx(items, count - i - 1)));
      json_object_put(items);
      char page_error[256];
      json_object *j = lie_wire_page(ordered, query, true, page_error);
      json_object_put(ordered);
      if (!j) {
        error_response(c, 400, page_error);
        return;
      }
      char *body = json_text(j);
      respond(c, 200, "application/json", body);
      free(body);
      return;
    }
    if (!strncmp(c->url, "/v1/models/", 11) && c->parser.method == HTTP_GET &&
        !query) {
      if (!decode_component(c->url + 11) || strcmp(c->url + 11, s->model_id) ||
          !backend_ready(s)) {
        error_response(c, 404, "model_not_found");
        return;
      }
      json_object *m = json_object_new_object();
      json_object_object_add(m, "id", json_object_new_string(s->model_id));
      json_object_object_add(m, "object", json_object_new_string("model"));
      json_object_object_add(m, "created", json_object_new_int64(0));
      json_object_object_add(m, "owned_by",
                             json_object_new_string(lie_backend_name()));
      lie_core_info info;
      lie_core_snapshot(s->worker, &info);
      json_object_object_add(m, "context_length",
                             json_object_new_uint64(info.model.context_tokens));
      json_object_object_add(
          m, "max_output_tokens",
          json_object_new_uint64(output_policy_limit(c->owner)));
      char *body = json_text(m);
      respond(c, 200, "application/json", body);
      free(body);
      return;
    }
    error_response(c, 404, "not_found");
    return;
  }
  if (!strcmp(c->url,"/actuator/llm/prefill")) {
    if(query){error_response(c,400,"unexpected_query");return;}
    prefill_control(c);return;
  }
  if (c->parser.method != HTTP_GET) {
    error_response(c, 405, "method_not_allowed");
    return;
  }
  char *body = NULL;
  if (!strncmp(c->url, "/actuator/metrics/", 18)) {
    update_throughput(s,false);
    lie_tag filters[LIE_MAX_TAGS];
    size_t count;
    if (!decode_component(c->url + 18) || !query_tags(query, filters, &count)) {
      error_response(c, 400, "invalid_filter");
      return;
    }
    lie_metric_status st =
        lie_metrics_detail(s->metrics, c->url + 18, filters, count, &body);
    if (st != LIE_METRIC_OK) {
      error_response(c,
                     st == LIE_METRIC_NOT_FOUND ? 404
                     : st == LIE_METRIC_INVALID ? 400
                                                : 500,
                     "metric_unavailable");
      return;
    }
  } else {
    if (query) {
      error_response(c, 400, "unexpected_query");
      return;
    }
    if (!strcmp(c->url, "/actuator"))
      body = discovery();
    else if (!strcmp(c->url, "/actuator/metrics"))
      body = lie_metrics_names(s->metrics);
    else if (!strcmp(c->url, "/actuator/prometheus")) {
      update_throughput(s,false);
      body = lie_metrics_prometheus(s->metrics);
      respond(c, 200, PROM_TYPE, body);
      free(body);
      return;
    } else if (!strcmp(c->url, "/monitor")) {
      respond(c, 200, "text/html; charset=utf-8", PAGE);
      return;
    } else if (!strcmp(c->url, "/actuator/health/liveness")) {
      respond(c, 200, JSON_TYPE, "{\"status\":\"UP\"}");
      return;
    } else if (!strcmp(c->url, "/actuator/health") ||
               !strcmp(c->url, "/actuator/health/readiness")) {
      bool ready = backend_ready(s);
      respond(c, ready ? 200 : 503, JSON_TYPE,
              ready ? "{\"status\":\"UP\"}"
                    : "{\"status\":\"OUT_OF_SERVICE\"}");
      return;
    } else if (!strcmp(c->url, "/actuator/info")) {
      json_object *j = json_object_new_object();
      json_object_object_add(j, "application",
                             json_object_new_string("synapse-lie"));
      json_object_object_add(j, "version", json_object_new_string("0.1.0-dev"));
      json_object_object_add(j, "build_id",
                             json_object_new_string(LIE_BUILD_ID));
      json_object_object_add(j, "instance",
                             json_object_new_string(s->instance));
      json_object_object_add(j, "backend", backend_json(s));
      json_object_object_add(j, "inference_verified",
                             json_object_new_boolean(false));
      body = json_text(j);
    } else if (!strcmp(c->url, "/actuator/llm")) {
      body = llm_json(s);
    } else {
      error_response(c, 404, "not_found");
      return;
    }
  }
  respond(c, 200, JSON_TYPE, body);
  free(body);
}
static int on_url(llhttp_t *p, const char *data, size_t n) {
    connection *c = p->data;
    if (n >= sizeof(c->url) - c->url_size) { error_response(c, 400, "target_too_long"); return HPE_USER; }
    memcpy(c->url + c->url_size, data, n); c->url_size += n; c->url[c->url_size] = 0; return 0;
}
static int on_header(llhttp_t *p, const char *data, size_t n) {
    (void)data; connection *c = p->data; c->headers_size += n;
    if (c->headers_size > MAX_HEADERS) { error_response(c, 431, "headers_too_large"); return HPE_USER; } return 0;
}
static int on_headers(llhttp_t *p) {
    connection *c = p->data;
    if (p->upgrade) { error_response(c, 400, "upgrade_unsupported"); return HPE_USER; }
    if (p->content_length > MAX_BODY) { error_response(c, 413, "body_too_large"); return HPE_USER; }
    return 0;
}
static int on_body(llhttp_t *p, const char *data, size_t n) {
    connection *c=p->data;
    if (n>MAX_BODY-c->body_size) { error_response(c,413,"body_too_large"); return HPE_USER; }
    size_t needed=c->body_size+n+1;
    if (needed>c->body_capacity) {
        size_t cap=c->body_capacity?c->body_capacity:4096;
        while (cap<needed) cap*=2;
        if (cap>MAX_BODY+1) cap=MAX_BODY+1;
        char *body=realloc(c->body,cap);
        if (!body) { error_response(c,500,"allocation_failed"); return HPE_USER; }
        c->body=body; c->body_capacity=cap;
    }
    memcpy(c->body+c->body_size,data,n); c->body_size+=n; c->body[c->body_size]=0; return 0;
}
static int complete(llhttp_t *p) {
    connection *c=p->data; c->input_done=true; return HPE_PAUSED;
}
static void alloc_buffer(uv_handle_t *h, size_t suggested, uv_buf_t *b) {
    (void)h; (void)suggested; b->base = malloc(8192); b->len = b->base ? 8192 : 0;
}
static void read_data(uv_stream_t *stream, ssize_t n, const uv_buf_t *b) {
    connection *c = stream->data;
    if (n > 0) {
        if (c->input_done) { free(b->base); close_connection(c); return; }
        c->wire_size += (size_t)n;
        if (c->wire_size > MAX_BODY + MAX_HEADERS + 2048) error_response(c, 413, "request_too_large");
        else {
            llhttp_errno_t e = llhttp_execute(&c->parser, b->base, (size_t)n);
            if (e != HPE_OK && e != HPE_PAUSED && !c->responded) error_response(c, 400, "invalid_http");
            else if (e==HPE_PAUSED && c->input_done && !c->responded) {
                const char *end=llhttp_get_error_pos(&c->parser);
                if (end && end<b->base+n) error_response(c,400,"pipelining_unsupported");
                else route(c);
            }
        }
    } else if (n < 0) close_connection(c);
    free(b->base);
}
static void closed(uv_handle_t *h) {
  connection *c = h->data;
  server *s = c->owner;
  if (--c->handles)
    return;
  if (c->writing || c->loan)
    abort();
  debug_request_end(c);
  if (c->stored) {
    stored_request *r = c->stored;
    r->foreground = NULL;
    lie_record_view v;
    lie_record_snapshot(r->record, &v);
    if (s->stopping)
      stored_dispose(r);
    else if (!v.done && !stored_start(r))
      lie_job_cancel(lie_record_job(r->record));
  }
  if (c->record)
    lie_record_release(c->record);
  if (c->choices)
    lie_choices_release(c->choices);
  else if (!c->record && c->job)
    lie_job_release(c->job);
  connection **p = &s->connections;
  while (*p && *p != c)
    p = &(*p)->next;
  if (*p)
    *p = c->next;
  --s->active;
  (void)lie_gauge_set(s->metrics, s->connections_meter, (double)s->active);
  json_object_put(c->calls);
  json_object_put(c->wire_options);
  for (unsigned i = 0; i < c->choice_count; ++i) {
    free(c->choice[i].text);
    free(c->choice[i].reasoning);
    json_object_put(c->choice[i].calls);
    json_object_put(c->choice[i].completion);
  }
  free(c->body);
  free(c->text);
  free(c->reasoning);
  free(c);
}
static void close_connection(connection *c) {
  if (c->closing)
    return;
  c->closing = true;
  if (c->job && (!c->stored || !c->stored->background))
    lie_job_cancel(c->job);
  if (c->choices)
    lie_choices_cancel(c->choices);
  uv_read_stop((uv_stream_t *)&c->tcp);
  if (c->poll_initialized) {
    uv_poll_stop(&c->output_poll);
    uv_close((uv_handle_t *)&c->output_poll, closed);
  }
  for (unsigned i = 0; i < c->choice_count; ++i)
    if (c->choice[i].initialized) {
      uv_poll_stop(&c->choice[i].poll);
      uv_close((uv_handle_t *)&c->choice[i].poll, closed);
      c->choice[i].poll.data = c;
    }
  uv_close((uv_handle_t *)&c->tcp, closed);
  if (!c->writing)
    release_loan(c);
}
static void accepted(uv_stream_t *stream, int status) {
    if (status < 0) return;
    listener *l = stream->data; server *s = l->owner;
    connection *c = calloc(1, sizeof(*c)); if (!c) return;
    if (uv_tcp_init(&s->loop, &c->tcp)) { free(c); return; }
    c->owner = s; c->management = l->management; c->started = lie_monotonic_ns(); c->tcp.data = c; c->handles=1;
    c->next = s->connections; s->connections = c; ++s->active;
    if (uv_accept(stream, (uv_stream_t *)&c->tcp) || s->active > MAX_CONNECTIONS) { close_connection(c); return; }
    (void)lie_gauge_set(s->metrics, s->connections_meter, (double)s->active);
    int send_bytes=16384; (void)uv_send_buffer_size((uv_handle_t *)&c->tcp,&send_bytes);
    (void)uv_tcp_nodelay(&c->tcp,1);
    llhttp_init(&c->parser, HTTP_REQUEST, &s->settings); c->parser.data = c;
    if (uv_read_start((uv_stream_t *)&c->tcp, alloc_buffer, read_data)) close_connection(c);
}
static void tick(uv_timer_t *timer) {
  server *s = timer->data;
  uint64_t now_ns = lie_monotonic_ns();
  (void)lie_gauge_set(s->metrics, s->uptime,
                      (double)(now_ns - s->started) / 1e9);
  (void)lie_gauge_set(s->metrics, s->ready, backend_ready(s) ? 1 : 0);
  if (s->worker) {
    lie_worker_info info;
    lie_worker_snapshot(s->worker, &info);
    update_throughput(s,false);
    if (info.generated_tokens > s->generated_seen) {
      (void)lie_counter_add(
          s->metrics, s->tokens,
          (double)(info.generated_tokens - s->generated_seen));
      s->generated_seen = info.generated_tokens;
    }
    if (info.generated_reasoning_tokens > s->reasoning_seen) {
      (void)lie_counter_add(
          s->metrics, s->reasoning_tokens,
          (double)(info.generated_reasoning_tokens - s->reasoning_seen));
      s->reasoning_seen = info.generated_reasoning_tokens;
    }
    const uint64_t values[] = {info.reasoning_only_stops, info.length_in_reasoning,
                               info.length_in_answer, info.forced_reasoning_tokens};
    bool changed = false;
    for (unsigned i = 0; i < 4; ++i) if (values[i] > s->reasoning_diagnostics_seen[i]) {
      (void)lie_counter_add(s->metrics, s->reasoning_diagnostics[i],
                           (double)(values[i] - s->reasoning_diagnostics_seen[i]));
      s->reasoning_diagnostics_seen[i] = values[i]; changed = true;
    }
    if (changed && s->debug_timings) {
      printf("LIE reasoning: thought-only stops %llu | length in reasoning %llu | length in answer %llu | forced close tokens %llu | totals since core creation\n",
        (unsigned long long)values[0], (unsigned long long)values[1],
        (unsigned long long)values[2], (unsigned long long)values[3]);
      fflush(stdout);
    }
  }
  for (connection *c = s->connections; c; c = c->next)
    if (now_ns - c->started >= ((c->job || c->await_cancel || c->replay)
                                    ? s->inference_timeout_ns
                                    : TIMEOUT_NS))
      close_connection(c);
  for (connection *c = s->connections; c; c = c->next)
    if (c->replay)
      pump_replay(c);
  stored_request *r = s->stored;
  while (r) {
    stored_request *next = r->next;
    lie_record_view v;
    lie_record_snapshot(r->record, &v);
    if (!r->foreground && !v.done) {
      if (now_ns - r->started > s->inference_timeout_ns)
        lie_job_cancel(lie_record_job(r->record));
    }
    if (!r->foreground && v.done) {
      lie_record *live = lie_records_get(s->records, v.id, (int64_t)time(NULL));
      if (live)
        lie_record_release(live);
      else
        stored_dispose(r);
    }
    r = next;
  }
}
static void worker_event(uv_poll_t *poll, int status, int events) {
  (void)events;
  server *s = poll->data;
  if (status < 0)
    abort();
  lie_worker_drain(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    if (c->job || c->await_cancel || c->replay)
      pump_job(c);
  lie_worker_info info;
  lie_worker_snapshot(s->worker, &info);
  uint64_t settled=info.completed_requests+info.cancelled_requests+info.failed_requests;
  update_throughput(s,settled!=s->settled_seen||info.state==LIE_STOPPED);
  s->settled_seen=settled;
  (void)lie_gauge_set(s->metrics, s->ready, backend_ready(s) ? 1 : 0);
  if (s->stopping && info.state == LIE_STOPPED &&
      !uv_is_closing((uv_handle_t *)poll)) {
    uv_poll_stop(poll);
    uv_close((uv_handle_t *)poll, NULL);
  }
}
static void close_handle(uv_handle_t *handle, void *data) {
  server *s = data;
  if (s && s->worker_poll_initialized &&
      handle == (uv_handle_t *)&s->worker_poll)
    return;
  if (s)
    for (stored_request *r = s->stored; r; r = r->next)
      if (r->polling && handle == (uv_handle_t *)&r->poll)
        return;
  if (!uv_is_closing(handle))
    uv_close(handle, NULL);
}
static void shutdown_server(uv_signal_t *signal, int number) {
  (void)number;
  server *s = signal->data;
  if (s->stopping)
    return;
  s->stopping = true;
  if (s->worker)
    lie_worker_stop(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    close_connection(c);
  stored_request *r = s->stored;
  while (r) {
    stored_request *next = r->next;
    if (!r->foreground)
      stored_dispose(r);
    r = next;
  }
  uv_walk(&s->loop, close_handle, s);
}
static bool init_metrics(server *s) {
    lie_metric_spec spec = {"runtime.uptime", "Runtime uptime", "seconds", LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->uptime)) return false;
    spec = (lie_metric_spec){"runtime.ready", "Model and executor ready", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->ready)) return false;
    spec = (lie_metric_spec){"http.connections.active", "Open HTTP connections", NULL, LIE_GAUGE, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->connections_meter)) return false;
    spec = (lie_metric_spec){"llm.requests.rejected", "Requests refused before inference", NULL, LIE_COUNTER, NULL, 0};
    lie_tag tag = {"reason", "backend_unavailable"};
    if (lie_metrics_register(s->metrics, &spec, &tag, 1, &s->rejected)) return false;
    tag.value="queue_full";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->rejected_capacity)) return false;
    tag.value="invalid_request";
    if (lie_metrics_register(s->metrics,&spec,&tag,1,&s->rejected_invalid)) return false;
    spec = (lie_metric_spec){"llm.responses.tool_errors", "Completed model outputs rejected by tool protocol validation", NULL, LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics,&spec,NULL,0,&s->tool_errors)) return false;
    spec = (lie_metric_spec){"llm.tokens.generated", "Confirmed generated tokens", "tokens", LIE_COUNTER, NULL, 0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->tokens)) return false;
    spec = (lie_metric_spec){
        "llm.tokens.reasoning",
        "Confirmed generated tokens selected in reasoning frames",
        "tokens",
        LIE_COUNTER,
        NULL,
        0};
    if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->reasoning_tokens))
      return false;
    const char *diagnostic_names[] = {"llm.responses.reasoning_only", "llm.responses.length_reasoning",
        "llm.responses.length_answer", "llm.tokens.reasoning_forced"};
    const char *diagnostic_help[] = {"Natural stops with reasoning but no answer bytes",
        "Output limits reached during reasoning", "Output limits reached during answer",
        "Confirmed forced reasoning-close tokens, included in generated tokens"};
    for (unsigned i = 0; i < 4; ++i) {
      spec = (lie_metric_spec){diagnostic_names[i], diagnostic_help[i], NULL, LIE_COUNTER, NULL, 0};
      if (lie_metrics_register(s->metrics, &spec, NULL, 0, &s->reasoning_diagnostics[i])) return false;
    }
    const char *loop_names[]={"llm.loop.tokens","llm.loop.jobs","llm.loop.episodes","llm.loop.stopped","llm.loop.reasoning","llm.loop.answer"};
    const char *loop_help[]={"Accepted output IDs observed for exact repetition","Jobs with a suspected token loop","Distinct consecutive repetition episodes","Jobs cancelled by explicit loop stop policy","Episodes detected during reasoning","Episodes detected during answer"};
    for(unsigned i=0;i<6;++i){
      spec=(lie_metric_spec){loop_names[i],loop_help[i],NULL,LIE_COUNTER,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->loop_counters[i]))return false;
    }
    const char *loop_gauges[]={"llm.loop.last.period","llm.loop.last.repetitions","llm.loop.last.tokens"};
    for(unsigned i=0;i<3;++i){
      spec=(lie_metric_spec){loop_gauges[i],"Latest detected exact repetition; absent before first hit",NULL,LIE_GAUGE,NULL,0};
      if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->loop_last[i])||
         lie_gauge_unset(s->metrics,s->loop_last[i]))return false;
    }
    spec=(lie_metric_spec){"llm.prefill.prepared_scope","1 selects preparation/prefill interval union; 0 completed executor calls",NULL,LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->preparation_scope)||
       lie_gauge_set(s->metrics,s->preparation_scope,0))return false;
    spec=(lie_metric_spec){"llm.prefill.active","Accepted prefill phases still preparing or executing; rates unavailable until cohort retirement",NULL,LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->preparation_active)||
       lie_gauge_set(s->metrics,s->preparation_active,0))return false;
    const char *prep_gauges[]={"llm.preparation.available","llm.preparation.valid","llm.preparation.io_pending","llm.preparation.tickets"};
    lie_meter *prep_meters[]={&s->preparation_available,&s->preparation_valid,&s->preparation_io,&s->preparation_tickets};
    for(unsigned k=0;k<4;++k){
        spec=(lie_metric_spec){prep_gauges[k],"Owner-published preparation state; unavailable providers expose available=0",NULL,LIE_GAUGE,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,NULL,0,prep_meters[k])||lie_gauge_set(s->metrics,*prep_meters[k],0))return false;
    }
    const char *prep_kinds[]={"prepared","consumed","discarded","read"};
    const char *prep_memory[]={"plan","stage","reader","reader_output_borrow"};
    for(unsigned k=0;k<4;++k){
        lie_tag tag={"kind",prep_kinds[k]};
        spec=(lie_metric_spec){"llm.preparation.volume","Prepared/consumed/discarded F32 row bytes and encoded physical read bytes","bytes",LIE_COUNTER,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->preparation_bytes[k]))return false;
        tag.value=prep_memory[k];
        spec=(lie_metric_spec){"llm.preparation.memory","Owned plan/stage/reader allocations; reader output borrows stage, do not add it again","bytes",LIE_GAUGE,NULL,0};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->preparation_memory[k])||lie_gauge_set(s->metrics,s->preparation_memory[k],0))return false;
    }
    spec=(lie_metric_spec){"llm.preparation.wait","Sum submit-to-completion-observed; includes owner delay and may overlap compute","seconds",LIE_COUNTER,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->preparation_wait))return false;
    for(unsigned n=0;n<2;++n){
        const char *phase=n?"decode":"prefill";
        const char *suffix[]={"tokens","duration","throughput","throughput.instant"};
        const char *description[]={"Confirmed executor tokens; prefill excludes restored prefixes",
            "Canonical phase time; prefill prepared_scope selects interval union, otherwise completed calls",
            "Total confirmed tokens / canonical phase time since core creation",
            "Confirmed tokens / canonical phase time in the current completed chunk"};
        lie_meter *meter[]={&s->phase_tokens[n],&s->phase_duration[n],&s->phase_mean[n],&s->phase_chunk[n]};
        const char *unit[]={"tokens","seconds","tokens_per_second","tokens_per_second"};
        for(unsigned k=0;k<4;++k){
            char name[64];snprintf(name,sizeof(name),"llm.%s.%s",phase,suffix[k]);
            spec=(lie_metric_spec){name,description[k],unit[k],k<2?LIE_COUNTER:LIE_GAUGE,NULL,0};
            if(lie_metrics_register(s->metrics,&spec,NULL,0,meter[k]))return false;
            if(k>=2&&lie_gauge_unset(s->metrics,*meter[k]))return false;
        }
    }
    spec=(lie_metric_spec){"llm.diagnostic.enabled","Optional shared core diagnostics enabled","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->diagnostic_enabled))return false;
    spec=(lie_metric_spec){"llm.diagnostic.valid","Shared diagnostic clocks and counters remain exact","",LIE_GAUGE,NULL,0};
    if(lie_metrics_register(s->metrics,&spec,NULL,0,&s->diagnostic_valid))return false;
    for(unsigned i=0;i<8;++i){
        spec=(lie_metric_spec){"llm.diagnostic.time","Completed enabled intervals; per-job gaps and blocking overlap","seconds",LIE_COUNTER,NULL,0};
        lie_tag phase={"phase",pipeline_phase_names[i]};
        if(lie_metrics_register(s->metrics,&spec,&phase,1,&s->diagnostic_time[i]))return false;}
    for(unsigned i=0;i<4;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill.calls","llm.diagnostic.prefill.tokens","llm.diagnostic.prefill.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by new input size per executor call",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"input_tokens",diagnostic_buckets[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->diagnostic_bucket[i][k]))return false;
    }
    for(unsigned i=0;i<6;++i){
        spec=(lie_metric_spec){"llm.completion.observations","Natural-stop observations from the shared core","responses",LIE_COUNTER,NULL,0};
        lie_tag tag={"kind",completion_kinds[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->completion_counters[i]))return false;
    }
    for(unsigned i=0;i<2;++i)for(unsigned k=0;k<3;++k){
        const char *names[]={"llm.diagnostic.prefill_shape.calls","llm.diagnostic.prefill_shape.tokens","llm.diagnostic.prefill_shape.duration"};
        spec=(lie_metric_spec){names[k],"Prefill grouped by configured full chunk versus remainder",k==2?"seconds":k==1?"tokens":"calls",LIE_COUNTER,NULL,0};
        lie_tag tag={"shape",diagnostic_shapes[i]};
        if(lie_metrics_register(s->metrics,&spec,&tag,1,&s->diagnostic_shape[i][k]))return false;
    }
    double buckets[] = {.001, .01, .1, 1, 5};
    spec = (lie_metric_spec){"http.server.requests", "Connection acceptance to response enqueue; not write completion", "seconds", LIE_TIMER, buckets, 5};
    const char *methods[] = {"GET", "POST", "OTHER"}, *statuses[] = {"2xx", "4xx", "5xx"};
    for (size_t m = 0; m < 3; ++m) for (size_t st = 0; st < 3; ++st) {
        lie_tag tags[] = {{"method", methods[m]}, {"status", statuses[st]}};
        if (lie_metrics_register(s->metrics, &spec, tags, 2, &s->http[m][st])) return false;
    }
    return true;
}
static int start_listener(server *s, listener *l, const char *host, int port, bool management) {
    l->owner = s; l->management = management;
    int rc = uv_tcp_init(&s->loop, &l->tcp); if (rc) return rc;
    l->tcp.data = l; struct sockaddr_in address;
    rc = uv_ip4_addr(host, port, &address); if (rc) return rc;
    rc = uv_tcp_bind(&l->tcp, (const struct sockaddr *)&address, 0); if (rc) return rc;
    return uv_listen((uv_stream_t *)&l->tcp, MAX_CONNECTIONS, accepted);
}
static int number(const char *s, int maximum) {
    char *end; errno = 0; long value = strtol(s, &end, 10);
    return errno || !*s || *end || value < 1 || value > maximum ? -1 : (int)value;
}
static int port_number(const char *s) { return number(s,65535); }
int main(int argc, char **argv) {
  setlocale(LC_ALL, "C");
  int port = 19879, management_port = 19880;
  const char *host = "127.0.0.1", *management_host = "127.0.0.1";
  bool debug_timings=false;
  bool diagnostics=false,debug_pipeline=false,debug_loops=false,debug_completions=false;
  const char *debug_request_dir=NULL;
  lie_loop_options loop_options;lie_loop_options_init(&loop_options);
  const char *model_id =
      lie_backend_is_synthetic() ? "cpu-test-fixture" : "qwen3.8-flash-next";
  lie_worker_options options;
  lie_core_options_init(&options);
  lie_generation_policy generation_policy;
  lie_generation_policy_init(&generation_policy);
  lie_prefill_options prefill;
  lie_prefill_options_init(&prefill);
  lie_steering_model_options steering;
  lie_steering_model_options_init(&steering);
  unsigned steering_seen=0;
  lie_records_options record_options = {128, 256u * 1024u * 1024u, 3600};
  int timeout_ms = (int)(INFERENCE_TIMEOUT_NS / 1000000);
  for (int i = 1; i < argc; ++i) {
    const char *key = lie_cache_option_name(argv[i]);
    int penalty_arg=lie_penalty_cli(&generation_policy.penalties,
        &generation_policy.frequency_penalty,&generation_policy.presence_penalty,
        key,i+1<argc?argv[i+1]:NULL);
    if (penalty_arg<0) {fprintf(stderr,"Invalid value for %s\n",key);return 2;}
    if (penalty_arg) {++i;continue;}

    if (!strcmp(key, "--build-info")) {
      printf(
          "{\"build_id\":\"%s\",\"engine\":\"%s\",\"source_pin\":\"%s\","
          "\"ownership\":\"%s\",\"dense_sampling\":\"%s\",\"hardware_qualified\":false,\"cache_retention_"
          "policy\":\"%s\",\"checkpoint_compression\":%s,\"checkpoint_codec\":"
          "\"%s\",\"ds4_cache_policy\":%s,\"state_format\":\"%s\"}\n",
          LIE_BUILD_ID, lie_backend_name(), lie_backend_source_pin(),
          lie_backend_ownership(), lie_backend_dense_sampling(),
          LIE_CACHE_UTILITY ? "ds4-time-token-byte-utility-v1" : "lru",
          lie_state_compression_enabled() ? "true" : "false",
          lie_state_compression_codec(),
          LIE_DS4_CACHE_POLICY ? "true" : "false", lie_backend_state_format());
      return 0;
    }
    if (!strcmp(key, "--help")) {
      puts(lie_penalty_cli_help());
      puts(
          "Usage: synapse-lie-server [--host IPv4] [--port N] "
          "[--management-host IPv4] [--management-port N]\n  [--model "
          "FIRST-SHARD.gguf] [--model-mtp PREDICTOR.gguf --mtp-draft-tokens "
          "N] [--model-vision PROJECTOR.gguf] [--model-id ID] [--context "
          "128..1048576] [--rope-scaling native|yarn2|yarn4] [--prefill-chunk "
          "1..32768] [--prefill-capacity 1..32768] [--max-active 1..8] "
          "[--max-output-tokens N] [--thinking on|off] [--reasoning-budget N] [--request-timeout-ms "
          "N] [--debug-timings] [--diagnostics] [--debug-pipeline] [--debug-loops] [--debug-completions] "
          "[--debug-request-dir PRIVATE-DIRECTORY] [--loop-detection off|report|stop] [--loop-max-period 256] "
          "[--loop-min-repeats 4] [--loop-min-tokens 128] [--response-store-ram-mb 256] "
          "[--response-store-records 128] [--response-store-ttl-seconds 3600] "
          "[--kv-cache-ram-mb 4096] "
          "[--kv-cache-policy ds4|legacy]\n  [--kv-cache-min-tokens 512] "
          "[--kv-cache-cold-max-tokens 30000] "
          "[--kv-cache-continued-interval-tokens 10000]\n  "
          "[--kv-cache-boundary-trim-tokens 32] "
          "[--kv-cache-boundary-align-tokens 2048] [--kv-cache-text-prefix "
          "on|off] [--kv-cache-capture-finish on|off]\n  [--kv-disk-dir "
          "ABSOLUTE-DIRECTORY --kv-disk-space-mb N --kv-disk-staging-mb "
          "N]\n  [--dir-steering-file LAYER-MAJOR.f32 "
          "--dir-steering-ffn -100..100 --dir-steering-attn -100..100]\n"
          "Steering uses fixed initial model-wide scales (defaults FFN 1, "
          "attention 0), "
          "a bounded 16 MiB vector bank and shared RAM/SSD semantic identity. "
          "Live scale changes and numerical GPU qualification remain pending.\n"
          "Without --model: management only. Embedded Gufo requires an "
          "opt-in HIP build.\nAR, explicit MTP and vision (also combined) "
          "with per-sequence sampling and configurable reasoning. OpenAI "
          "function "
          "tools (execution by client). Credit-driven native decode batching. "
          "RAM prefix cache is on by default; zero disables it. KV disk "
          "persistence is opt-in. MTP requires an explicit predictor; KV "
          "reuse requires complete admitted predictor state. Prefix restore "
          "uses fresh request sampling; no exact-session resume.\nCache "
          "budget MB units are binary MiB (1048576 bytes). Legacy --prefix-* "
          "and --cache-* aliases remain accepted.\nModel execution on shared "
          "hardware requires the coordination lease.\n--build-info reports "
          "the compiled provider without opening a model.\n"
          "--debug-timings prints human-readable prefill/decode rates to "
          "stdout "
          "from the same core snapshot and rate function as the management "
          "API. "
          "Chunk and lifetime mean use completed executor time, excluding "
          "waits.\n--diagnostics enables optional shared-core pipeline counters "
          "in API/Prometheus. --debug-pipeline also prints readable summaries, "
          "including prefill input sizes, executor gaps, output-credit waits "
          "and cache work. Both are off by default; compare enabled/disabled "
          "runs to measure observation cost. Gaps and blocking can overlap.\n"
          "Token-loop detection defaults to report: exact consecutive output "
          "IDs, periods 1..256 (maximum 512), at least 4 copies and 128 tokens. "
          "--debug-loops or --debug-pipeline prints the shared core observations. "
          "Explicit stop cancels the affected job after a completed decode burst; "
          "it never fabricates an answer or EOS. Repetitions can be legitimate.");
      return 0;
    }
    if(!strcmp(key,"--debug-timings")){debug_timings=true;continue;}
    if(!strcmp(key,"--debug-completions")){debug_completions=true;continue;}
    if(!strcmp(key,"--debug-loops")){debug_loops=true;continue;}
    if(!strcmp(key,"--diagnostics")){diagnostics=true;continue;}
    if(!strcmp(key,"--debug-pipeline")){diagnostics=true;debug_pipeline=true;debug_timings=true;continue;}
    if (i + 1 == argc) {
      fputs("Missing option value\n", stderr);
      return 2;
    }
    if(!strcmp(key,"--debug-request-dir")){
      debug_request_dir=argv[++i];if(*debug_request_dir!='/')return 2;
    }else if(!strcmp(key,"--loop-detection")){
      const char *mode=argv[++i];
      if(!strcmp(mode,"off"))loop_options.mode=LIE_LOOP_OFF;
      else if(!strcmp(mode,"report"))loop_options.mode=LIE_LOOP_REPORT;
      else if(!strcmp(mode,"stop"))loop_options.mode=LIE_LOOP_STOP;
      else return 2;
    }else if(!strcmp(key,"--loop-max-period")||!strcmp(key,"--loop-min-repeats")||!strcmp(key,"--loop-min-tokens")){
      int limit=!strcmp(key,"--loop-max-period")?LIE_TOKEN_LOOP_MAX_PERIOD:!strcmp(key,"--loop-min-repeats")?65536:1048576;
      int value=number(argv[++i],limit);if(value<1)return 2;
      if(!strcmp(key,"--loop-max-period"))loop_options.max_period=(uint32_t)value;
      else if(!strcmp(key,"--loop-min-repeats"))loop_options.min_repetitions=(uint32_t)value;
      else loop_options.min_tokens=(uint32_t)value;
    }else if (!strcmp(key, "--port"))
      port = port_number(argv[++i]);
    else if (!strcmp(key, "--management-port"))
      management_port = port_number(argv[++i]);
    else if (!strcmp(key, "--host"))
      host = argv[++i];
    else if (!strcmp(key, "--management-host"))
      management_host = argv[++i];
    else if (!strcmp(key, "--max-output-tokens")) {
      int value = number(argv[++i], LIE_CORE_MAX_OUTPUT);
      if (value < 1)
        return 2;
      generation_policy.max_output_tokens = (uint32_t)value;
    } else if (!strcmp(key, "--reasoning-budget")) {
      const char *value = argv[++i];
      int budget = !strcmp(value, "0") ? 0 : number(value, LIE_CORE_MAX_OUTPUT);
      if (budget < 0) return 2;
      generation_policy.reasoning.budget_tokens = (uint32_t)budget;
      generation_policy.reasoning.budget_set = 1;
    } else if (!strcmp(key, "--thinking")) {
      const char *value = argv[++i];
      if (!strcmp(value, "on"))
        generation_policy.reasoning.mode = LIE_THINKING_ON;
      else if (!strcmp(value, "off"))
        generation_policy.reasoning.mode = LIE_THINKING_OFF;
      else
        return 2;
    } else if (!strcmp(key, "--model"))
      options.model_path = argv[++i];
    else if (!strcmp(key, "--model-vision"))
      options.vision_model_path = argv[++i];
    else if (!strcmp(key, "--model-mtp"))
      options.mtp_model_path = argv[++i];
    else if (!strcmp(key, "--mtp-draft-tokens"))
      options.mtp_draft_tokens = (uint32_t)number(argv[++i], LIE_MTP_MAX_DRAFT);
    else if (!strcmp(key, "--model-id"))
      model_id = argv[++i];
    else if (!strcmp(key, "--context"))
      options.context = (uint32_t)number(argv[++i], LIE_WORKER_MAX_CONTEXT);
    else if (!strcmp(key, "--rope-scaling")) {
      if(!lie_rope_profile_parse(argv[++i], &options.rope_profile)) return 2;
    }
    else if (!strcmp(key, "--prefill-chunk"))
      options.chunk = (uint32_t)number(argv[++i], LIE_PREFILL_MAX_CHUNK);
    else if (!strcmp(key, "--prefill-capacity")) {
      int value=number(argv[++i], LIE_PREFILL_MAX_CHUNK);
      if(value<1)return 2;
      prefill.capacity_tokens=(uint32_t)value;
    }
    else if (!strcmp(key, "--response-store-ram-mb")) {
      int value = number(argv[++i], 4096);
      if (value < 1)
        return 2;
      record_options.max_bytes = (size_t)value * 1048576u;
    } else if (!strcmp(key, "--response-store-records")) {
      int value = number(argv[++i], 4096);
      if (value < 1)
        return 2;
      record_options.max_records = (size_t)value;
    } else if (!strcmp(key, "--response-store-ttl-seconds")) {
      int value = number(argv[++i], 2592000);
      if (value < 1)
        return 2;
      record_options.ttl_seconds = (uint64_t)value;
    } else if (!strcmp(key, "--max-active"))
      options.max_active = (uint32_t)port_number(argv[++i]);
    else if (!strcmp(key, "--kv-cache-ram-mb")) {
      const char *v = argv[++i];
      int mib = !strcmp(v, "0") ? 0 : number(v, 1048576);
      if (mib < 0) {
        fputs("Invalid KV RAM cache budget\n", stderr);
        return 2;
      }
      options.prefix_cache_bytes = (uint64_t)mib * 1024u * 1024u;
    } else if (!strcmp(key, "--kv-disk-dir"))
      options.ssd.directory = argv[++i];
    else if (!strcmp(key, "--kv-disk-space-mb") ||
             !strcmp(key, "--kv-disk-staging-mb")) {
      bool quota = !strcmp(key, "--kv-disk-space-mb");
      int mib = number(argv[++i], 1048576);
      if (mib < 0) {
        fputs("Invalid KV disk budget\n", stderr);
        return 2;
      }
      if (quota)
        options.ssd.quota_bytes = (uint64_t)mib * 1024u * 1024u;
      else
        options.ssd.staging_bytes = (uint64_t)mib * 1024u * 1024u;
    } else if (!strcmp(key, "--request-timeout-ms"))
      timeout_ms = number(argv[++i], 86400000);
    else if (!strncmp(key,"--dir-steering-",15)) {
      unsigned bit=!strcmp(key,"--dir-steering-file")?1u:!strcmp(key,"--dir-steering-ffn")?2u:4u;
      if((steering_seen&bit)||lie_steering_model_option(&steering,key,argv[++i])!=1){
        fputs("Invalid, duplicate or unavailable directional steering option\n",stderr);return 2;}
      steering_seen|=bit;
    }
    else {
      int rc = lie_cache_policy_option(&options.cache_policy, key, argv[i + 1]);
      if (rc != 1) {
        fputs(rc ? "Invalid KV cache policy value\n" : "Unknown option\n",
              stderr);
        return 2;
      }
      ++i;
    }
  }
  if(steering_seen&&(!steering.file||!options.model_path)){
    fputs("Directional steering requires --model and --dir-steering-file\n",stderr);return 2;
  }
  if ((options.ssd.directory &&
       (!options.model_path || *options.ssd.directory != '/' ||
        !options.ssd.quota_bytes || !options.ssd.staging_bytes)) ||
      (!options.ssd.directory &&
       (options.ssd.quota_bytes || options.ssd.staging_bytes))) {
    fputs("KV disk persistence requires --model, an absolute --kv-disk-dir, "
          "--kv-disk-space-mb and --kv-disk-staging-mb\n",
          stderr);
    return 2;
  }
  if (port < 0 || management_port < 0 ||
      (port == management_port && !strcmp(host, management_host))) {
    fputs("Invalid listener configuration\n", stderr);
    return 2;
  }
  if (!lie_loop_options_valid(&loop_options)||options.context < 128 || options.context > LIE_WORKER_MAX_CONTEXT ||
      options.chunk < 1 || options.chunk > LIE_PREFILL_MAX_CHUNK ||
      (prefill.capacity_tokens && options.chunk > prefill.capacity_tokens) || options.max_active < 1 ||
      options.max_active > LIE_DECODE_MAX_ROWS || timeout_ms < 100 ||
      !*model_id || strlen(model_id) > 128 ||
      !lie_utf8_valid(model_id, strlen(model_id), false) ||
      (options.model_path && !*options.model_path)) {
    fputs("Invalid model configuration\n", stderr);
    return 2;
  }
  if (options.vision_model_path &&
      (!LIE_VISION || !*options.vision_model_path)) {
    fputs("Vision admission is unavailable or empty\n", stderr);
    return 2;
  }
  if (options.mtp_draft_tokens && !options.mtp_model_path) {
    fputs("--mtp-draft-tokens requires --model-mtp\n", stderr);
    return 2;
  }
  if (options.mtp_model_path && (!LIE_MTP || !*options.mtp_model_path)) {
    fputs("MTP requires LIE_MTP=ON and a nonempty predictor path; KV cache "
          "requires complete admitted predictor state\n",
          stderr);
    return 2;
  }
  server s = {.debug_request_fd=-1};
  s.records = lie_records_create(&record_options);
  if (!s.records)
    return 1;
  s.started = lie_monotonic_ns();
  s.model_id = model_id;
  s.max_active = options.max_active;
  s.debug_timings=debug_timings;
  s.debug_pipeline=debug_pipeline;
  s.debug_loops=debug_loops||debug_pipeline;
  s.debug_completions=debug_completions||debug_pipeline;
  s.diagnostics_enabled=diagnostics;
  if(debug_request_dir){
    s.debug_request_fd=open(debug_request_dir,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);
    struct stat st;
    if(s.debug_request_fd<0||fstat(s.debug_request_fd,&st)||st.st_uid!=geteuid()||(st.st_mode&077)){
      fputs("Debug request directory must exist, be owner-only, and belong to the server user\n",stderr);
      if(s.debug_request_fd>=0)close(s.debug_request_fd);
      lie_records_destroy(s.records);return 2;
    }
  }
  s.inference_timeout_ns = (uint64_t)timeout_ms * 1000000;
  snprintf(s.instance, sizeof(s.instance), "%ld-%llu", (long)getpid(),
           (unsigned long long)s.started);
  s.metrics = lie_metrics_create(NULL, NULL);
  if (!s.metrics || !init_metrics(&s) || uv_loop_init(&s.loop)) {
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    return 1;
  }
  llhttp_settings_init(&s.settings);
  s.settings.on_url = on_url;
  s.settings.on_header_field = on_header;
  s.settings.on_header_value = on_header;
  s.settings.on_headers_complete = on_headers;
  s.settings.on_body = on_body;
  s.settings.on_message_complete = complete;
  int rc = start_listener(&s, &s.api, host, port, false);
  if (!rc)
    rc = start_listener(&s, &s.management, management_host, management_port,
                        true);
  if (rc) {
    fprintf(stderr, "Listener startup failed: %s\n", uv_strerror(rc));
    uv_walk(&s.loop, close_handle, NULL);
    uv_run(&s.loop, UV_RUN_DEFAULT);
    uv_loop_close(&s.loop);
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    return 1;
  }
  uv_timer_init(&s.loop, &s.timer);
  s.timer.data = &s;
  uv_timer_start(&s.timer, tick, 0, 250);
  uv_signal_init(&s.loop, &s.interrupt);
  s.interrupt.data = &s;
  uv_signal_start(&s.interrupt, shutdown_server, SIGINT);
  uv_signal_init(&s.loop, &s.terminate);
  s.terminate.data = &s;
  uv_signal_start(&s.terminate, shutdown_server, SIGTERM);
  if (options.model_path) {
    s.steering_enabled=steering.file!=NULL;
    s.worker = lie_core_create_prefill(&options,&prefill,steering.file?&steering:NULL);
    if(s.worker&&lie_core_set_loop_policy(s.worker,&loop_options,NULL)!=LIE_OK)lie_worker_stop(s.worker);
    if(s.worker&&diagnostics&&lie_core_diagnostics_enable(s.worker,true,NULL)!=LIE_OK)
      lie_worker_stop(s.worker);
    if (s.worker && lie_core_set_generation_policy(s.worker, &generation_policy,
                                                   NULL) != LIE_OK) {
      lie_worker_stop(s.worker);
    }
    rc = s.worker
             ? uv_poll_init(&s.loop, &s.worker_poll, lie_worker_fd(s.worker))
             : UV_ENOMEM;
    if (!rc) {
      s.worker_poll_initialized = true;
      s.worker_poll.data = &s;
      rc = uv_poll_start(&s.worker_poll, UV_READABLE, worker_event);
    }
    if (rc) {
      fprintf(stderr, "Worker startup failed: %s\n", uv_strerror(rc));
      if (s.worker)
        lie_worker_stop(s.worker);
      uv_walk(&s.loop, close_handle, NULL);
      uv_run(&s.loop, UV_RUN_DEFAULT);
      if (s.worker) {
        for (;;) {
          lie_worker_info info;
          lie_worker_snapshot(s.worker, &info);
          if (info.state == LIE_STOPPED)
            break;
          struct pollfd fd = {lie_worker_fd(s.worker), POLLIN, 0};
          (void)poll(&fd, 1, -1);
          lie_worker_drain(s.worker);
        }
        lie_worker_destroy(s.worker);
      }
      uv_loop_close(&s.loop);
      lie_metrics_destroy(s.metrics);
      return 1;
    }
  }
  printf("API http://%s:%d management http://%s:%d backend=%s\n", host, port,
         management_host, management_port,
         s.worker ? lie_backend_name() : "unavailable");
  fflush(stdout);
  uv_run(&s.loop, UV_RUN_DEFAULT);
  rc = uv_loop_close(&s.loop);
  lie_records_destroy(s.records);
  if (s.worker)
    lie_worker_destroy(s.worker);
  lie_metrics_destroy(s.metrics);
  if(s.debug_request_fd>=0)close(s.debug_request_fd);
  return rc ? 1 : 0;
}
