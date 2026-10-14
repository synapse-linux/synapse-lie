/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "actuator_api.h"

lie_actuator_view lie_http_actuator_view(connection *c) {
  return (lie_actuator_view){.owner = c->owner, .url = c->url,
                             .method = c->parser.method, .body = c->body,
                             .body_size = c->body_size,
                             .worker = c->owner->worker,
                             .metrics = c->owner->metrics,
                             .instance = c->owner->instance};
}
