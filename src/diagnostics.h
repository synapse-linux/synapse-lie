/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAGNOSTICS_INTERNAL_H
#define LIE_DIAGNOSTICS_INTERNAL_H
#include "lie/diagnostics.h"
typedef struct {
    bool enabled, valid;
    uint64_t started, snapshot_ns, prepare_ns, steering_ns, slot_scan_ns, store_ns;
} lie_host_cpu_probe;
void lie_host_cpu_begin(lie_host_cpu_probe *, bool enabled);
uint64_t lie_host_cpu_mark(lie_host_cpu_probe *);
void lie_host_cpu_add(lie_host_cpu_probe *, uint64_t started, uint64_t *bucket);
void lie_host_cpu_finish(lie_diagnostics_info *, lie_host_cpu_probe *);
void lie_diagnostics_add(lie_diagnostics_info *, uint64_t *, uint64_t);
uint64_t lie_diagnostics_service(lie_diagnostics_info *);
void lie_diagnostics_turn(lie_diagnostics_info *, uint64_t, uint64_t, bool);
#endif
