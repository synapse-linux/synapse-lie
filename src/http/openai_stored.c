/* SPDX-License-Identifier: MIT */
#include "openai_stored.h"
#include "openai_stored_metadata.h"
#include "openai_steering.h"
#include "openai_route_api.h"
#include "openai_wire.h"
#include "request_lifecycle.h"
#include "stored_lifecycle.h"
#include "url.h"
#include "lie/responses.h"
#include "lie/wire.h"
#include <llhttp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool lie_http_route_openai_stored(connection *c, char *query) {
  lie_http_stored_connection_view route = lie_http_stored_connection_borrow(c);
  server *s = route.owner;
  const char *prefix = NULL;
  bool responses = false;
  if (!strncmp(route.url, "/v1/responses/", 14)) {
    prefix = route.url + 14;
    responses = true;
  } else if (!strncmp(route.url, "/v1/chat/completions/", 21))
    prefix = route.url + 21;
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
        (route.method == HTTP_GET || route.method == HTTP_POST)) {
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
          .method = route.method,
          .body = route.body,
          .body_size = route.body_size,
          .steering_enabled = route.steering_enabled,
          .choices = stored.choices,
          .record = stored.record,
          .steering_choices = stored.steering_choices,
      };
      lie_http_stored_steering(c, &steering, id, choice, explicit_choice);
      return true;
    }
    if (!*tail && route.method == HTTP_GET && (responses || !query)) {
      bool stream = false;
      int64_t after = -1;
      if (responses && !lie_response_retrieve_query(query, &stream, &after)) {
        lie_http_error_response(c, 400, "invalid_retrieve_query");
        return true;
      }
      if (stream) {
        if (n >= route.request_id_capacity) {
          lie_http_error_response(c, 400, "invalid_id");
          return true;
        }
        if (!lie_http_begin_stored_replay(c, id, &stored, after))
          lie_http_error_response(c, 404, "response_not_found");
        return true;
      }
      char *body = lie_http_json_text(lie_http_stored_object(r));
      lie_http_respond(c, body ? 200 : 409, "application/json", body);
      free(body);
      return true;
    }
    if (!*tail && route.method == HTTP_DELETE && !query) {
      lie_http_stored_delete(s, id);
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
        route.method == HTTP_POST && !query) {
      lie_http_cancel_status status = lie_http_cancel_stored(c, id, stored.record);
      if (status == LIE_HTTP_CANCEL_REFUSED)
        lie_http_error_response(c, 400, "response_not_background");
      else if (status == LIE_HTTP_CANCEL_MISSING)
        lie_http_error_response(c, 404, "response_not_found");
      return true;
    }
    if (((responses && !strcmp(tail, "/input_items")) ||
         (!responses && !strcmp(tail, "/messages"))) &&
        route.method == HTTP_GET) {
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
    if (!responses && !*tail && route.method == HTTP_POST && !query) {
      json_object *metadata =
          lie_http_stored_metadata_parse(route.body, route.body_size);
      if (!metadata) {
        lie_http_error_response(c, 400, "invalid_metadata");
        return true;
      }
      lie_http_stored_set_metadata(r, metadata);
      json_object_put(metadata);
      char *body = lie_http_json_text(lie_http_stored_object(r));
      lie_http_respond(c, 200, "application/json", body);
      free(body);
      return true;
    }
    lie_http_error_response(c, 405, "method_not_allowed");
    return true;
  }
  if (!strcmp(route.url, "/v1/chat/completions") && route.method == HTTP_GET) {
    json_object *ordered = lie_http_stored_chat_list(s);
    if (!ordered) {
      lie_http_error_response(c, 500, "allocation_failed");
      return true;
    }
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
