/* SPDX-License-Identifier: MIT */
#include "server_internal.h"

char *lie_http_decorate_wire(connection *c, char *owned, bool stream) {
  lie_live_wire_view view = {
      .request_id = c->request_id,
      .reasoning = c->reasoning,
      .reasoning_bytes = c->reasoning_bytes,
      .event_token_end = c->delivery.event.token_offset + c->delivery.event.tokens,
      .options = c->stored ? c->stored->options : c->wire_options,
      .job = c->job,
      .logprob_cursor = &c->logprob_cursor,
      .responses = c->responses,
      .replay = c->replay,
      .logprobs = c->logprobs,
      .stored = c->stored != NULL,
      .store = c->stored && c->stored->store,
      .background = c->stored && c->stored->background,
      .multiple_choices = c->choices != NULL,
  };
  return lie_http_decorate_wire_view(&view, owned, stream);
}
