/* SPDX-License-Identifier: MIT */
#include "openai_stored.h"
#include "openai_steering.h"
#include "server_internal.h"
#include "stored_lifecycle.h"
#include "url.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

bool lie_http_route_openai_stored(connection *c, char *query) {
  server *s = c->owner;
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
      lie_http_error_response(c, 404, "not_found");
      return true;
    }
    memcpy(id, prefix, n);
    id[n] = 0;
    if (!lie_http_decode_component(id)) {
      lie_http_error_response(c, 400, "invalid_id");
      return true;
    }
    stored_request *r = lie_http_stored_find(s, id, responses);
    if (!r) {
      lie_http_error_response(c, 404, "response_not_found");
      return true;
    }
    lie_http_stored_route_view stored;
    lie_http_stored_route_snapshot(r, &stored);
    const char *tail = prefix + n;
    if ((!strcmp(tail, "/steering") || !strncmp(tail, "/steering/", 10)) &&
        !query &&
        (c->parser.method == HTTP_GET || c->parser.method == HTTP_POST)) {
      unsigned choice = 0;
      bool explicit_choice = tail[9] == '/';
      if (explicit_choice) {
        const char *p = tail + 10;
        if (!*p || (p[0] == '0' && p[1])) {
          lie_http_error_response(c, 400, "invalid_steering_choice");
          return true;
        }
        for (; *p; ++p) {
          if (*p < '0' || *p > '9' || choice > LIE_CORE_JOBS / 10) {
            lie_http_error_response(c, 400, "invalid_steering_choice");
            return true;
          }
          choice = choice * 10 + (unsigned)(*p - '0');
          if (choice >= LIE_CORE_JOBS) {
            lie_http_error_response(c, 400, "invalid_steering_choice");
            return true;
          }
        }
      }
      lie_http_stored_steering_view steering = {
          .method = c->parser.method,
          .body = c->body,
          .body_size = c->body_size,
          .steering_enabled = s->steering_enabled,
          .choices = stored.choices,
          .record = stored.record,
          .steering_choices = stored.steering_choices,
      };
      lie_http_stored_steering(c, &steering, id, choice, explicit_choice);
      return true;
    }
    if (!*tail && c->parser.method == HTTP_GET && (responses || !query)) {
      bool stream = false;
      int64_t after = -1;
      if (responses && !lie_response_retrieve_query(query, &stream, &after)) {
        lie_http_error_response(c, 400, "invalid_retrieve_query");
        return true;
      }
      if (stream) {
        c->record = lie_records_get(s->records, id, (int64_t)time(NULL));
        c->replay = true;
        c->replay_state.event = &c->delivery.event;
        c->responses = true;
        c->streaming = true;
        c->replay_after = after;
        lie_record_view v;
        lie_record_snapshot(c->record, &v);
        if (n >= sizeof(c->request_id)) {
          lie_http_error_response(c, 400, "invalid_id");
          return true;
        }
        memcpy(c->request_id, id, strlen(id) + 1);
        c->created = v.created;
        const lie_core_request *input = lie_record_input(c->record);
        c->buffer_tool_turn = input->chat.tool_count ||
                              input->tool_choice != LIE_TOOLS_AUTO ||
                              (input->stop_count && input->generation.logprobs);
        c->wire_options = json_object_get(stored.options);
        json_object_object_add(c->wire_options, "store",
                               json_object_new_boolean(stored.store));
        json_object_object_add(c->wire_options, "background",
                               json_object_new_boolean(stored.background));
        lie_http_pump_replay(c);
        return true;
      }
      char *body = lie_http_json_text(lie_http_stored_object(r));
      lie_http_respond(c, body ? 200 : 409, "application/json", body);
      free(body);
      return true;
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
      char *body = lie_http_json_text(j);
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return true;
    }
    if (responses && !strcmp(tail, "/cancel") &&
        c->parser.method == HTTP_POST && !query) {
      if (!lie_record_cancel(stored.record)) {
        lie_http_error_response(c, 400, "response_not_background");
        return true;
      }
      c->record = lie_records_get(s->records, id, (int64_t)time(NULL));
      c->await_cancel = true;
      lie_record_pump(stored.record);
      lie_http_pump_job(c);
      return true;
    }
    if (((responses && !strcmp(tail, "/input_items")) ||
         (!responses && !strcmp(tail, "/messages"))) &&
        c->parser.method == HTTP_GET) {
      json_object *instructions = NULL;
      json_object_object_get_ex(stored.options, "instructions", &instructions);
      json_object *items =
          responses ? lie_response_input_items(lie_record_input(stored.record),
                                               instructions ? 1 : 0)
                    : lie_chat_history_json(lie_record_input(stored.record));
      if (!items) {
        lie_http_error_response(c, 500, "history_unavailable");
        return true;
      }
      if (!responses) {
        json_object *response = lie_http_stored_object(r), *choices = NULL,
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
        lie_http_error_response(c, 400, page_error);
        return true;
      }
      char *body = lie_http_json_text(j);
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return true;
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
        lie_http_error_response(c, 400, "invalid_metadata");
        return true;
      }
      bool ok = true;
      json_object_object_foreach(metadata, k, v) {
        if (strlen(k) > 64 || !lie_json_text(v) ||
            json_object_get_string_len(v) > 512)
          ok = false;
      }
      if (!ok) {
        json_object_put(j);
        lie_http_error_response(c, 400, "invalid_metadata");
        return true;
      }
      lie_http_stored_set_metadata(r, metadata);
      json_object_put(j);
      char *body = lie_http_json_text(lie_http_stored_object(r));
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return true;
    }
    lie_http_error_response(c, 405, "method_not_allowed");
    return true;
  }
  if (!strcmp(c->url, "/v1/chat/completions") && c->parser.method == HTTP_GET) {
    json_object *items = json_object_new_array();
    for (stored_request *r = s->stored; r;) {
      lie_http_stored_route_view stored;
      lie_http_stored_route_snapshot(r, &stored);
      if (!stored.responses) {
        lie_record_view v;
        lie_record_snapshot(stored.record, &v);
        if (lie_http_stored_find(s, v.id, false)) {
          json_object *o = lie_http_stored_object(r);
          if (o)
            json_object_array_add(items, o);
        }
      }
      r = stored.next;
    }
    json_object *ordered = json_object_new_array();
    size_t count = json_object_array_length(items);
    for (size_t i = 0; i < count; ++i)
      json_object_array_add(ordered, json_object_get(json_object_array_get_idx(
                                         items, count - i - 1)));
    json_object_put(items);
    char page_error[256];
    json_object *j = lie_wire_page(ordered, query, true, page_error);
    json_object_put(ordered);
    if (!j) {
      lie_http_error_response(c, 400, page_error);
      return true;
    }
    char *body = lie_http_json_text(j);
    lie_http_respond(c, 200, "application/json", body);
    free(body);
    return true;
  }
  return false;
}
