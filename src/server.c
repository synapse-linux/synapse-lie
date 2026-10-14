/* SPDX-License-Identifier: MIT */
#include "lie/choices.h"
#include "lie/metrics.h"
#include "lie/model_config.h"
#include "lie/records.h"
#include "lie/responses.h"
#include "lie/state.h"
#include "lie/tools.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include "output_json.h"
#include "http/server_internal.h"
#include "http/actuator_api.h"
#include "http/telemetry.h"
#include <errno.h>
#include <json-c/json.h>
#include <llhttp.h>
#include <locale.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <uv.h>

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
void lie_http_pump_job(connection *c);
static void pump_choices(connection *c);
void lie_http_pump_replay(connection *c);
static void job_error(connection *, const lie_job_info *);
static char *decorate_wire(connection *, char *, bool);
static void closed(uv_handle_t *h);
lie_actuator_view lie_http_actuator_view(connection *c) {
  return (lie_actuator_view){.owner = c->owner, .url = c->url,
                             .method = c->parser.method, .body = c->body,
                             .body_size = c->body_size,
                             .worker = c->owner->worker,
                             .metrics = c->owner->metrics,
                             .instance = c->owner->instance};
}
char *lie_http_json_text(json_object *j) {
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
    else if (!c->closing) lie_http_pump_job(c);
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
void lie_http_respond(connection *c, int code, const char *type,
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
    char *body=lie_http_json_text(j); lie_http_respond(c,code,"application/json",body); free(body);
}
void lie_http_error_detail(connection *c, int code, const char *key, const char *message) {
    error_parameter(c,code,key,message,NULL);
}
void lie_http_error_response(connection *c, int code, const char *key) { lie_http_error_detail(c,code,key,reason(code)); }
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
json_object *lie_http_stored_object(stored_request *r) {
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
stored_request *lie_http_stored_find(server *s, const char *id, bool responses) {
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
void lie_http_stored_steering(connection *c,stored_request *r,const char *id,
                            unsigned choice,bool explicit_choice){
  if(r->choices>1&&!explicit_choice){lie_http_error_response(c,409,"steering_choice_required");return;}
  if(choice>=r->choices){lie_http_error_response(c,400,"invalid_steering_choice");return;}
  if(choice&&!c->owner->steering_enabled){lie_http_error_response(c,501,"steering_unavailable");return;}
  lie_job *job=choice?r->steering_choices[choice]:lie_record_job(r->record);
  if(!job){lie_http_error_response(c,409,"steering_job_unavailable");return;}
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
    if(!valid){lie_http_error_response(c,400,"invalid_steering_scales");return;}
    lie_error error={0};lie_status status=lie_job_change_steering(job,&settings,&ticket,&error);
    if(status!=LIE_OK){
      int code=status==LIE_UNSUPPORTED?501:status==LIE_INVALID?400:status==LIE_BACKEND_FAILED?500:409;
      lie_http_error_detail(c,code,status==LIE_UNSUPPORTED?"steering_unavailable":status==LIE_RESOURCE_LIMIT?"steering_change_pending":"steering_change_refused",error.message);return;
    }
  }
  lie_job_steering_info info={.abi_version=LIE_JOB_STEERING_ABI,.struct_bytes=sizeof(info)};
  if(lie_job_steering_snapshot(job,&info,NULL)!=LIE_OK){lie_http_error_response(c,500,"steering_snapshot_unavailable");return;}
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
  if(lie_job_steering_schedule_snapshot(job,&planned,NULL)!=LIE_OK){json_object_put(out);lie_http_error_response(c,500,"steering_snapshot_unavailable");return;}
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
  char *body=lie_http_json_text(out);lie_http_respond(c,ticket?202:200,"application/json",body);free(body);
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
      lie_http_pump_replay(c);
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
              lie_http_error_response(c, 429, "response_store_full");
            return;
          }
          c->stored->completion = json_object_get(complete);
        }
        if (!c->streaming) {
          c->logprobs = false;
          char *body = lie_http_json_text(complete);
          lie_http_respond(c, 200, "application/json", body);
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
    lie_http_error_detail(c,invalid?400:503,invalid?"invalid_request":"inference_failed",
                 info->error[0]?info->error:"inference_failed");
}
uint32_t lie_http_output_policy_limit(server *s) {
  lie_generation_policy p;
  lie_generation_policy_init(&p);
  if (s->worker)
    (void)lie_core_generation_policy_snapshot(s->worker, &p, NULL);
  return p.max_output_tokens;
}
bool lie_http_backend_ready(server *s) {
    if (!s->worker || s->stopping) return false;
    lie_worker_info info; lie_worker_snapshot(s->worker,&info);
    return info.state==LIE_READY;
}
static void output_event(uv_poll_t *poll, int status, int events) {
    connection *c=poll->data;
    if (status<0 || !(events&UV_READABLE)) { close_connection(c); return; }
    (void)lie_job_event_drain(c->job);
    lie_http_pump_job(c);
}
/* Observers replay the C journal. Only the original foreground/background
 * consumer drains the job fd and returns inference credits. */
void lie_http_pump_replay(connection *c) {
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
void lie_http_pump_job(connection *c) {
  if (c->replay) {
    lie_http_pump_replay(c);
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
      stored_request *r = lie_http_stored_find(c->owner, v.id, true);
      char *body = r ? lie_http_json_text(lie_http_stored_object(r)) : NULL;
      lie_http_respond(c, body ? 200 : 404, "application/json", body);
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
            lie_http_error_detail(c, 502, "invalid_tool_output", info.error);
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
                       : lie_http_json_text(lie_response_object(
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
          lie_http_respond(c, 200, "application/json", response);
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
              ? lie_http_json_text(lie_response_object(c->request_id, c->owner->model_id,
                                              c->created, c->text,
                                              c->text_bytes, NULL, &info))
              : lie_wire_completion(c->request_id, c->owner->model_id,
                                    c->created, c->text, c->text_bytes, &info);
      lie_http_respond(c, 200, "application/json", response);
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
void lie_http_submit_chat(connection *c) {
  server *s = c->owner;
  if (!lie_http_backend_ready(s)) {
    lie_counter_add(s->metrics, s->rejected, 1);
    lie_http_error_response(c, 503, "backend_unavailable");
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
        lie_http_error_response(c, 400, "invalid_previous_response_id");
        return;
      }
      stored_request *prior =
          lie_http_stored_find(s, json_object_get_string(previous), true);
      if (!prior ||
          !lie_record_history(prior->record, &history, &history_storage)) {
        json_object_put(root);
        lie_http_error_response(c, 400, "previous_response_unavailable");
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
    lie_http_error_response(c,400,"invalid_steering_plan");return;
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
      lie_http_error_response(c, 500, "allocation_failed");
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
    lie_http_error_response(c, 503, "backend_unavailable");
    return;
  }
  if (request.max_tokens > generation_policy.max_output_tokens) {
    lie_chat_free(&request);
    lie_http_error_response(c, 400, "max_output_tokens_exceeds_policy");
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
      lie_http_error_response(c, 429, "response_store_full");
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
      lie_http_error_response(c, 429, "response_store_full");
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
    lie_http_error_response(c,
                   result == 2   ? 429
                   : result == 3 ? 400
                                 : 503,
                   result == 2   ? "queue_full"
                   : result == 3 ? "invalid_request"
                                 : "backend_unavailable");
    return;
  }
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
      lie_http_error_response(c, 429, "response_store_full");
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
      lie_http_error_response(c, 500, "background_unavailable");
      return;
    }
    c->job = NULL;
    char *body = lie_http_json_text(lie_http_stored_object(stored));
    lie_http_respond(c, 200, "application/json", body);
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
  lie_http_pump_job(c);
}
static void route(connection *c) {
  char *query = strchr(c->url, '?');
  if (query) *query++ = 0;
  if (c->management) lie_http_route_actuator(c, query);
  else lie_http_route_openai(c, query);
}
static int on_url(llhttp_t *p, const char *data, size_t n) {
    connection *c = p->data;
    if (n >= sizeof(c->url) - c->url_size) { lie_http_error_response(c, 400, "target_too_long"); return HPE_USER; }
    memcpy(c->url + c->url_size, data, n); c->url_size += n; c->url[c->url_size] = 0; return 0;
}
static int on_header(llhttp_t *p, const char *data, size_t n) {
    (void)data; connection *c = p->data; c->headers_size += n;
    if (c->headers_size > MAX_HEADERS) { lie_http_error_response(c, 431, "headers_too_large"); return HPE_USER; } return 0;
}
static int on_headers(llhttp_t *p) {
    connection *c = p->data;
    if (p->upgrade) { lie_http_error_response(c, 400, "upgrade_unsupported"); return HPE_USER; }
    if (p->content_length > MAX_BODY) { lie_http_error_response(c, 413, "body_too_large"); return HPE_USER; }
    return 0;
}
static int on_body(llhttp_t *p, const char *data, size_t n) {
    connection *c=p->data;
    if (n>MAX_BODY-c->body_size) { lie_http_error_response(c,413,"body_too_large"); return HPE_USER; }
    size_t needed=c->body_size+n+1;
    if (needed>c->body_capacity) {
        size_t cap=c->body_capacity?c->body_capacity:4096;
        while (cap<needed) cap*=2;
        if (cap>MAX_BODY+1) cap=MAX_BODY+1;
        char *body=realloc(c->body,cap);
        if (!body) { lie_http_error_response(c,500,"allocation_failed"); return HPE_USER; }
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
        if (c->wire_size > MAX_BODY + MAX_HEADERS + 2048) lie_http_error_response(c, 413, "request_too_large");
        else {
            llhttp_errno_t e = llhttp_execute(&c->parser, b->base, (size_t)n);
            if (e != HPE_OK && e != HPE_PAUSED && !c->responded) lie_http_error_response(c, 400, "invalid_http");
            else if (e==HPE_PAUSED && c->input_done && !c->responded) {
                const char *end=llhttp_get_error_pos(&c->parser);
                if (end && end<b->base+n) lie_http_error_response(c,400,"pipelining_unsupported");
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
  (void)lie_gauge_set(s->metrics, s->ready, lie_http_backend_ready(s) ? 1 : 0);
  if (s->worker) {
    lie_worker_info info;
    lie_worker_snapshot(s->worker, &info);
    lie_http_update_throughput(s,false);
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
      lie_http_pump_replay(c);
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
      lie_http_pump_job(c);
  lie_worker_info info;
  lie_worker_snapshot(s->worker, &info);
  uint64_t settled=info.completed_requests+info.cancelled_requests+info.failed_requests;
  lie_http_update_throughput(s,settled!=s->settled_seen||info.state==LIE_STOPPED);
  s->settled_seen=settled;
  (void)lie_gauge_set(s->metrics, s->ready, lie_http_backend_ready(s) ? 1 : 0);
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
  bool config_check=false;
  lie_loop_options loop_options;lie_loop_options_init(&loop_options);
  const char *model_id =
      lie_backend_is_synthetic() ? "cpu-test-fixture" : "qwen3.8-flash-next";
  lie_worker_options options;
  lie_core_options_init(&options);
  lie_generation_policy generation_policy;
  lie_generation_policy_init(&generation_policy);
  lie_prefill_options prefill;
  lie_prefill_options_init(&prefill);
  lie_model_config *model_config = NULL;
  char config_error[256];
  if (lie_model_config_cli_open(argc, argv, &model_config, config_error,
                                sizeof(config_error)) < 0) {
    fprintf(stderr, "Model configuration: %s\n", config_error);
    return 2;
  }
  if (model_config)
    lie_model_config_apply(model_config, &options, &prefill,
                            &generation_policy, &model_id);
  lie_steering_model_options steering;
  lie_steering_model_options_init(&steering);
  unsigned steering_seen=0;
  lie_records_options record_options = {128, 256u * 1024u * 1024u, 3600};
  int timeout_ms = (int)(INFERENCE_TIMEOUT_NS / 1000000);
  for (int i = 1; i < argc; ++i) {
    const char *key = lie_cache_option_name(argv[i]);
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
      puts(
          "Usage: synapse-lie-server [--host IPv4] [--port N] "
          "[--management-host IPv4] [--management-port N]\n  [--model "
          "FIRST-SHARD.gguf] [--model-mtp PREDICTOR.gguf --mtp-draft-tokens "
          "N] [--model-vision PROJECTOR.gguf] [--model-id ID] [--context "
          "128..1048576] [--config-dir DIR --profile NAME] [--config-check] [--rope-scaling native|yarn2|yarn4] [--prefill-chunk "
          "1..32768] [--prefill-capacity 1..32768] [--max-active 1..8] "
          "[--max-output-tokens N] [--thinking on|off] [--reasoning-budget N] [--request-timeout-ms "
          "N] [--debug-timings] [--diagnostics] [--debug-pipeline] [--debug-loops] [--debug-completions] "
          "[--loop-detection off|report|stop] [--loop-max-period 256] "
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
    if (!strcmp(key, "--config-dir") || !strcmp(key, "--profile")) {
      if (++i == argc) return 2;
      continue;
    }
    if (!strcmp(key, "--config-check")) {config_check=true;continue;}
    if(!strcmp(key,"--debug-timings")){debug_timings=true;continue;}
    if(!strcmp(key,"--debug-completions")){debug_completions=true;continue;}
    if(!strcmp(key,"--debug-loops")){debug_loops=true;continue;}
    if(!strcmp(key,"--diagnostics")){diagnostics=true;continue;}
    if(!strcmp(key,"--debug-pipeline")){diagnostics=true;debug_pipeline=true;debug_timings=true;continue;}
    if (i + 1 == argc) {
      fputs("Missing option value\n", stderr);
      return 2;
    }
    if(!strcmp(key,"--loop-detection")){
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
  if (model_config && lie_model_config_resolve(model_config,
                                               &options, config_error,
                                               sizeof(config_error))) {
    fprintf(stderr, "Model configuration: %s\n", config_error);
    return 2;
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
  if (config_check) {
    if (!model_config) {
      fputs("--config-check requires --config-dir\n", stderr);
      return 2;
    }
    return lie_model_config_print_resolved(stdout, model_config, &options,
                                            &prefill, &generation_policy) ? 1 : 0;
  }
  server s = {0};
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
  s.inference_timeout_ns = (uint64_t)timeout_ms * 1000000;
  snprintf(s.instance, sizeof(s.instance), "%ld-%llu", (long)getpid(),
           (unsigned long long)s.started);
  s.metrics = lie_metrics_create(NULL, NULL);
  if (!s.metrics || !lie_http_init_metrics(&s) || uv_loop_init(&s.loop)) {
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
  return rc ? 1 : 0;
}
