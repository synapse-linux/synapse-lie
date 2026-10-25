/* SPDX-License-Identifier: MIT */
#ifndef LIE_MDNS_PUBLISHER_H
#define LIE_MDNS_PUBLISHER_H

#include <stdint.h>
#include <uv.h>

/* LIE owns this lifetime contract. SDK types remain inside the adapter.
 * Adapted from feature/mdns-publisher@b748950f32d79792c28eb912b9a186691d4a73f4. */
typedef struct lie_mdns_publisher lie_mdns_publisher;
typedef enum {
  LIE_MDNS_AVAILABLE,
  LIE_MDNS_DISABLED,
  LIE_MDNS_ABI_MISMATCH
} lie_mdns_support;

/* Side-effect-free dependency check; creates no Avahi client. */
lie_mdns_support lie_mdns_publisher_check(void);
/* Both listeners must already be in listen state. *out must be NULL.
 * Pending/colliding groups keep their exact name and SDK recovery policy.
 * Failure leaves *out NULL; a timer close may still need the loop drained. */
int lie_mdns_publisher_start(lie_mdns_publisher **out, uv_loop_t *loop,
                             uint16_t api_port, const char *instance);
/* Withdraws immediately, clears *out and frees the timer after uv_close.
 * Call before any generic uv_walk closure, then drain the loop. */
void lie_mdns_publisher_stop(lie_mdns_publisher **publisher);

#endif
