/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SQLITE_ROUTER_ROW_H
#define LIE_QUAL_SQLITE_ROUTER_ROW_H
#include <stdbool.h>
#include <stdint.h>

/* One position from one original prefill. The native projection appends the
 * shared-expert gate in column 512. Only the 512 routed columns are compared. */
enum { ROUTE_POSITION=5175, ROUTE_BATCH=1080, ROUTE_BLOCK=17,
       ROUTE_WIDTH=2560, ROUTE_EXPERTS=512, ROUTE_USED=10 };
struct sqlite_route_row {
    float input[ROUTE_WIDTH], logits[ROUTE_EXPERTS], weights[ROUTE_USED];
    int32_t ids[ROUTE_USED];
    bool projected, selected, weighted, failed;
};
extern struct sqlite_route_row route_row;
#endif
