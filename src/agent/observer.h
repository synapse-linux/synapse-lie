/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_OBSERVER_H
#define LIE_AGENT_OBSERVER_H
#include "observation.h"
#define LA_OBSERVER_CLIENTS 8u
#define LA_OBSERVER_HEADER_BYTES 8192u
#define LA_OBSERVER_STALL_MS 5000
#define LA_OBSERVER_HEARTBEAT_MS 15000
typedef struct la_observer la_observer;
int la_observer_options(json_object *config, bool *enabled, unsigned *port, la_error *);
/* Explicit opt-in, IPv4 loopback only. Port zero chooses an ephemeral port.
 * Authentication is independent of inference keys and regenerated per epoch. */
la_observer *la_observer_open(la_store *, const char *epoch, unsigned port, la_error *);
/* Bounded nonblocking work. Observers never own model credits or run control. */
void la_observer_poll(la_observer *);
json_object *la_observer_info(const la_observer *);
void la_observer_close(la_observer **);
#endif
