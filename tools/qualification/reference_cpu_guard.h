/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_REFERENCE_CPU_GUARD_H
#define LIE_QUALIFICATION_REFERENCE_CPU_GUARD_H

#include <stdbool.h>
#include <stdint.h>

/* Standalone, single-process reference diagnostic only. Not a LIE backend.
 * Install after backend registration and before any backend/model creation.
 * The pinned GGML device API is internal; its source must be qualified with
 * the diagnostic. No uninstall or late backend registration is supported.
 * Host allocation and tensor transfers remain available. Every CPU graph
 * execution, including a planned graph, returns failure before computation.
 */
bool lie_reference_cpu_guard_install(void);
bool lie_reference_cpu_guard_intact(void);

struct lie_reference_cpu_guard_counts {
    uint64_t backends_created;
    uint64_t direct_graphs_refused;
    uint64_t planned_graphs_refused;
};

struct lie_reference_cpu_guard_counts lie_reference_cpu_guard_counts(void);

#endif
