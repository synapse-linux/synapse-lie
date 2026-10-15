/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_TRANSPORT_H
#define LIE_HTTP_STORED_TRANSPORT_H
#include "stored_lifecycle.h"
#include <uv.h>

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
/* During server shutdown, protect stored poll handles from generic uv_walk
 * closure; the stored owner closes them with their record-aware callback. */
bool lie_http_stored_owns_handle(struct server *s, const uv_handle_t *handle);
#endif
