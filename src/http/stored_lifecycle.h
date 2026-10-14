/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_LIFECYCLE_H
#define LIE_HTTP_STORED_LIFECYCLE_H
#include "lie/core.h"
#include "lie/records.h"
#include "lie/worker.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stdint.h>
#include <uv.h>
typedef struct server server;
typedef struct stored_request stored_request;
/* Transport lends these fields during one stored-lifecycle operation. It
 * retains ownership of the loop, record store, list and model identity. */
typedef struct {
  struct stored_request **head;
  lie_records *records;
  uv_loop_t *loop;
  const char *model_id;
  uint64_t inference_timeout_ns;
} lie_http_stored_owner_view;
lie_http_stored_owner_view lie_http_stored_owner_borrow(struct server *s);
/* Connection iteration belongs to transport; the stored owner only names the
 * record whose replay observers need another pump. */
void lie_http_stored_notify_replays(struct server *s, lie_record *record);
/* Borrowed only during one stored-route call on the server's libuv thread.
 * The lifecycle retains the record, options and steering jobs. */
typedef struct lie_http_stored_route_view {
  struct stored_request *next;
  lie_record *record;
  json_object *options;
  lie_job *const *steering_choices;
  unsigned choices;
  bool responses, store, background;
} lie_http_stored_route_view;
/* The server owns each stored request; these operations run on its libuv loop.
 */
struct stored_request *lie_http_stored_find(struct server *s, const char *id,
                                            bool responses);
void lie_http_stored_route_snapshot(struct stored_request *r,
                                    lie_http_stored_route_view *out);
void lie_http_stored_set_metadata(struct stored_request *r,
                                  json_object *metadata);
/* Project one retained object using the stored owner's borrowed model ID. */
json_object *lie_http_stored_object(struct stored_request *r);
void lie_http_stored_delete(struct server *s, const char *id);
/* Return an owned, oldest-first array of visible stored Chat completions. */
json_object *lie_http_stored_chat_list(struct server *s);
/* Borrow completed record history; the caller frees *storage. */
bool lie_http_stored_history(struct stored_request *r, lie_core_request *out,
                             void **storage);
/* Charge and retain one terminal multi-choice object. The caller keeps its
 * own JSON reference and sends the HTTP failure if charging is refused. */
bool lie_http_stored_complete_choices(struct stored_request *r,
                                       json_object *complete);
bool lie_http_stored_start(struct stored_request *r);
/* The stored owner releases its foreground reference before beginning a
 * background pump. The caller still owns its connection and response. */
bool lie_http_stored_begin_background(struct stored_request *r);
/* During server shutdown, protect stored poll handles from generic uv_walk
 * closure; the stored owner closes them with their record-aware callback. */
bool lie_http_stored_owns_handle(struct server *s, const uv_handle_t *handle);
void lie_http_stored_dispose(struct stored_request *r);
/* Drop the foreground reference after its connection handles have closed. */
void lie_http_stored_detach(struct stored_request *r, bool stopping);
/* Run retained-record timeout and expiry on the server's libuv thread. */
void lie_http_stored_tick(struct server *s, uint64_t now_ns);
/* Retire records without a foreground connection during server shutdown. */
void lie_http_stored_shutdown(struct server *s);
#endif
