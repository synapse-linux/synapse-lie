/* SPDX-License-Identifier: MIT */
#include "reference_cpu_guard.h"

#include "ggml-backend-impl.h"

#include <stdatomic.h>
#include <stddef.h>

_Static_assert(GGML_BACKEND_API_VERSION == 2,
               "Requalify the reference guard for a new GGML backend API");

/* The reference is a one-shot C1 diagnostic. Installation is single threaded
 * and precedes all backend creation. Only counters are changed afterwards. */
static ggml_backend_dev_t cpu_device;
static ggml_backend_t (*cpu_init)(ggml_backend_dev_t, const char *);
static _Atomic uint64_t backends_created;
static _Atomic uint64_t direct_graphs_refused;
static _Atomic uint64_t planned_graphs_refused;

static enum ggml_status refuse_graph(ggml_backend_t backend,
                                     struct ggml_cgraph *graph) {
    (void)backend;
    (void)graph;
    atomic_fetch_add_explicit(&direct_graphs_refused, 1, memory_order_relaxed);
    return GGML_STATUS_FAILED;
}

static enum ggml_status refuse_plan(ggml_backend_t backend,
                                    ggml_backend_graph_plan_t plan) {
    (void)backend;
    (void)plan;
    atomic_fetch_add_explicit(&planned_graphs_refused, 1, memory_order_relaxed);
    return GGML_STATUS_FAILED;
}

static ggml_backend_t guarded_init(ggml_backend_dev_t device,
                                   const char *params) {
    if (device != cpu_device || !cpu_init)
        return NULL;
    ggml_backend_t backend = cpu_init(device, params);
    if (!backend)
        return NULL;
    backend->iface.graph_compute = refuse_graph;
    backend->iface.graph_plan_compute = refuse_plan;
    atomic_fetch_add_explicit(&backends_created, 1, memory_order_relaxed);
    return backend;
}

bool lie_reference_cpu_guard_install(void) {
    if (cpu_device)
        return false;
    ggml_backend_dev_t found = NULL;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU)
            continue;
        if (found || !device->reg ||
            device->reg->api_version != GGML_BACKEND_API_VERSION ||
            !device->iface.init_backend)
            return false;
        found = device;
    }
    if (!found)
        return false;
    cpu_init = found->iface.init_backend;
    cpu_device = found;
    found->iface.init_backend = guarded_init;
    return true;
}

bool lie_reference_cpu_guard_intact(void) {
    if (!cpu_device || cpu_device->iface.init_backend != guarded_init)
        return false;
    size_t count = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t device = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            if (device != cpu_device)
                return false;
            ++count;
        }
    }
    return count == 1;
}

struct lie_reference_cpu_guard_counts lie_reference_cpu_guard_counts(void) {
    return (struct lie_reference_cpu_guard_counts){
        .backends_created = atomic_load_explicit(&backends_created,
                                                  memory_order_relaxed),
        .direct_graphs_refused = atomic_load_explicit(&direct_graphs_refused,
                                                      memory_order_relaxed),
        .planned_graphs_refused = atomic_load_explicit(&planned_graphs_refused,
                                                       memory_order_relaxed),
    };
}
