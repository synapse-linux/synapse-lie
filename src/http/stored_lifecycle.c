/* SPDX-License-Identifier: MIT */
#include "stored_lifecycle.h"
#include "stored_transport.h"
#include "openai_stored_wire.h"
#include "stored_request_internal.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

stored_request *lie_http_stored_find(server *s, const char *id,
                                     bool responses) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  lie_record *record = lie_records_get(owner.records, id, (int64_t)time(NULL));
  if (!record)
    return NULL;
  stored_request *found = NULL;
  for (stored_request *r = *owner.head; r; r = r->next) {
    if (r->record == record && r->responses == responses) {
      found = r;
      break;
    }
  }
  lie_record_release(record);
  return found;
}
void lie_http_stored_route_snapshot(stored_request *r,
                                    lie_http_stored_route_view *out) {
  *out = (lie_http_stored_route_view){
      .next = r->next,
      .record = r->record,
      .options = r->options,
      .steering_choices = r->steering_choices,
      .choices = r->choices,
      .responses = r->responses,
      .store = r->store,
      .background = r->background,
  };
}
void lie_http_stored_set_metadata(stored_request *r,
                                  json_object *metadata) {
  json_object_object_add(r->options, "metadata", json_object_get(metadata));
}
void lie_http_stored_delete(server *s, const char *id) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  lie_records_delete(owner.records, id);
}
json_object *lie_http_stored_chat_list(server *s) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  json_object *items = json_object_new_array();
  if (!items)
    return NULL;
  lie_records_expire(owner.records, (int64_t)time(NULL));
  for (stored_request *r = *owner.head; r; r = r->next) {
    if (r->responses || !lie_record_visible(r->record))
      continue;
    json_object *item = lie_http_stored_object(r);
    if (item)
      json_object_array_add(items, item);
  }
  json_object *ordered = json_object_new_array();
  if (!ordered) {
    json_object_put(items);
    return NULL;
  }
  size_t count = json_object_array_length(items);
  for (size_t i = 0; i < count; ++i)
    json_object_array_add(ordered, json_object_get(json_object_array_get_idx(
                                       items, count - i - 1)));
  json_object_put(items);
  return ordered;
}
bool lie_http_stored_history(stored_request *r, lie_core_request *out,
                             void **storage) {
  return r && lie_record_history(r->record, out, storage);
}
bool lie_http_stored_complete_choices(stored_request *r,
                                       json_object *complete) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(r->owner);
  size_t charge = strlen(json_object_to_json_string_ext(
                      complete, JSON_C_TO_STRING_PLAIN)) *
                      8 +
                  8192;
  if (!lie_record_charge(r->record, charge)) {
    lie_record_view view;
    lie_record_snapshot(r->record, &view);
    lie_records_delete(owner.records, view.id);
    return false;
  }
  r->completion = json_object_get(complete);
  return true;
}
json_object *lie_http_stored_object(stored_request *r) {
  if (!r)
    return NULL;
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(r->owner);
  const lie_stored_wire_view view = {
      r->record, r->options, r->completion, owner.model_id,
      r->responses, r->store, r->background};
  return lie_http_project_stored(&view);
}

static void stored_release_choices(stored_request *r) {
  for (unsigned i = 1; i < r->choices; ++i) {
    if (r->steering_choices[i])
      lie_job_release(r->steering_choices[i]);
    r->steering_choices[i] = NULL;
  }
}
static void stored_closed(uv_handle_t *h) {
  stored_request *r = h->data;
  stored_release_choices(r);
  lie_record_release(r->record);
  json_object_put(r->options);
  json_object_put(r->completion);
  free(r);
}
void lie_http_stored_dispose(stored_request *r) {
  if (r->closing)
    return;
  r->closing = true;
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(r->owner);
  stored_request **p = owner.head;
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
void lie_http_stored_detach(stored_request *r, bool stopping) {
  r->foreground = NULL;
  lie_record_view v;
  lie_record_snapshot(r->record, &v);
  if (stopping)
    lie_http_stored_dispose(r);
  else if (!v.done && !lie_http_stored_start(r))
    lie_job_cancel(lie_record_job(r->record));
}
void lie_http_stored_tick(server *s, uint64_t now_ns) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  stored_request *r = *owner.head;
  while (r) {
    stored_request *next = r->next;
    lie_record_view v;
    lie_record_snapshot(r->record, &v);
    if (!r->foreground && !v.done &&
        now_ns - r->started > owner.inference_timeout_ns)
      lie_job_cancel(lie_record_job(r->record));
    if (!r->foreground && v.done) {
      lie_record *live = lie_records_get(owner.records, v.id, (int64_t)time(NULL));
      if (live)
        lie_record_release(live);
      else
        lie_http_stored_dispose(r);
    }
    r = next;
  }
}
void lie_http_stored_shutdown(server *s) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  stored_request *r = *owner.head;
  while (r) {
    stored_request *next = r->next;
    if (!r->foreground)
      lie_http_stored_dispose(r);
    r = next;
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
  lie_http_stored_notify_replays(r->owner, r->record);
}
bool lie_http_stored_start(stored_request *r) {
  if (r->polling)
    return true;
  lie_job *job = lie_record_job(r->record);
  if (!job)
    return false;
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(r->owner);
  if (uv_poll_init(owner.loop, &r->poll, lie_job_event_fd(job)))
    return false;
  r->poll.data = r;
  r->polling = true;
  if (uv_poll_start(&r->poll, UV_READABLE, stored_event))
    return false;
  return lie_record_pump(r->record);
}
bool lie_http_stored_begin_background(stored_request *r) {
  r->foreground = NULL;
  return lie_http_stored_start(r);
}
bool lie_http_stored_owns_handle(server *s, const uv_handle_t *handle) {
  const lie_http_stored_owner_view owner = lie_http_stored_owner_borrow(s);
  for (stored_request *r = *owner.head; r; r = r->next)
    if (r->polling && handle == (const uv_handle_t *)&r->poll)
      return true;
  return false;
}
