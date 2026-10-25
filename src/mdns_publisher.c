/* SPDX-License-Identifier: MIT */
/* SDK adapter adapted from the first-party publisher branch pinned in the header. */
#include "mdns_publisher.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if LIE_HAS_MDNS
#include <synapse/mdns.h>
_Static_assert(SYNAPSE_MDNS_API_MAJOR == 1, "LIE publisher requires SDK headers for ABI 1");

#define LIE_MDNS_POLL_MS 100u
struct lie_mdns_publisher {
  uv_timer_t timer;
  synapse_mdns_publisher *sdk;
  bool reported, last_committed;
  uint32_t last_retries;
  char last_reason[SYNAPSE_MDNS_REASON_CAP];
};

lie_mdns_support lie_mdns_publisher_check(void) {
  return synapse_mdns_api_major() == 1 ? LIE_MDNS_AVAILABLE
                                     : LIE_MDNS_ABI_MISMATCH;
}
static const char *bounded_reason(char *reason, size_t capacity) {
  reason[capacity - 1] = 0;
  if (!*reason)
    return "none";
  for (const unsigned char *p = (const unsigned char *)reason; *p; ++p)
    if (!((*p >= 'a' && *p <= 'z') || (*p >= '0' && *p <= '9') || *p == '-'))
      return "invalid-sdk-reason";
  return reason;
}
static bool report_state(lie_mdns_publisher *state) {
  bool committed = false;
  uint32_t retries = 0;
  char raw[SYNAPSE_MDNS_REASON_CAP] = {0};
  if (!synapse_mdns_publish_state(state->sdk, &committed, &retries,
                                  raw, sizeof(raw))) {
    fputs("LIE mDNS publisher state unavailable; advertisement stopped\n", stderr);
    return false;
  }
  const char *reason = bounded_reason(raw, sizeof(raw));
  if (!state->reported || committed != state->last_committed ||
      retries != state->last_retries || strcmp(reason, state->last_reason)) {
    fprintf(stderr, "LIE mDNS publisher committed=%s retries=%lu reason=%s\n",
            committed ? "true" : "false", (unsigned long)retries, reason);
    state->reported = true;
    state->last_committed = committed;
    state->last_retries = retries;
    snprintf(state->last_reason, sizeof(state->last_reason), "%s", reason);
  }
  return true;
}
static void deactivate(lie_mdns_publisher *state) {
  uv_timer_stop(&state->timer);
  synapse_mdns_publish_stop(&state->sdk);
}
static void poll_publisher(uv_timer_t *timer) {
  lie_mdns_publisher *state = timer->data;
  if (synapse_mdns_publish_iterate(state->sdk) < 0) {
    fputs("LIE mDNS publisher iteration failed; advertisement stopped\n", stderr);
    deactivate(state);
  } else if (!report_state(state)) {
    deactivate(state);
  }
}
static void publisher_closed(uv_handle_t *handle) {
  free(handle->data);
}
void lie_mdns_publisher_stop(lie_mdns_publisher **publisher) {
  if (!publisher || !*publisher)
    return;
  lie_mdns_publisher *state = *publisher;
  *publisher = NULL;
  deactivate(state);
  uv_close((uv_handle_t *)&state->timer, publisher_closed);
}
int lie_mdns_publisher_start(lie_mdns_publisher **out, uv_loop_t *loop,
                             uint16_t api_port, const char *instance) {
  if (!out || *out || !loop || !api_port || !instance || !*instance ||
      strlen(instance) > 63 || lie_mdns_publisher_check() != LIE_MDNS_AVAILABLE)
    return -1;
  lie_mdns_publisher *state = calloc(1, sizeof(*state));
  if (!state)
    return -1;
  synapse_mdns_publication publication = {0};
  snprintf(publication.instance, sizeof(publication.instance), "%s", instance);
  snprintf(publication.type, sizeof(publication.type), "_synapse-lie._tcp");
  publication.port = api_port;
  static const uint8_t txt_api[] = "api=1", txt_protocol[] = "protocol=http";
  publication.txt_count = 2;
  publication.txt[0].length = sizeof(txt_api) - 1;
  memcpy(publication.txt[0].bytes, txt_api, sizeof(txt_api) - 1);
  publication.txt[1].length = sizeof(txt_protocol) - 1;
  memcpy(publication.txt[1].bytes, txt_protocol, sizeof(txt_protocol) - 1);
  char reason[SYNAPSE_MDNS_REASON_CAP] = {0};
  if (synapse_mdns_publish_start(&state->sdk, &publication, 2000, true,
                                 reason, sizeof(reason)) || !state->sdk) {
    fprintf(stderr, "LIE mDNS publisher start failed reason=%s\n",
            bounded_reason(reason, sizeof(reason)));
    synapse_mdns_publish_stop(&state->sdk);
    free(state);
    return -1;
  }
  if (uv_timer_init(loop, &state->timer)) {
    fputs("LIE mDNS publisher timer initialization failed\n", stderr);
    synapse_mdns_publish_stop(&state->sdk);
    free(state);
    return -1;
  }
  state->timer.data = state;
  *out = state;
  if (!report_state(state) ||
      uv_timer_start(&state->timer, poll_publisher, LIE_MDNS_POLL_MS,
                      LIE_MDNS_POLL_MS)) {
    lie_mdns_publisher_stop(out);
    return -1;
  }
  return 0;
}
#else
lie_mdns_support lie_mdns_publisher_check(void) { return LIE_MDNS_DISABLED; }
int lie_mdns_publisher_start(lie_mdns_publisher **out, uv_loop_t *loop,
                             uint16_t api_port, const char *instance) {
  (void)out; (void)loop; (void)api_port; (void)instance;
  return -1;
}
void lie_mdns_publisher_stop(lie_mdns_publisher **publisher) {
  if (publisher)
    *publisher = NULL;
}
#endif
