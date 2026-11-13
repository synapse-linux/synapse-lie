/* SPDX-License-Identifier: MIT */
/* Synthetic allocation/refusal checks only: no model and no neural forward. */
#include "reference_cpu_guard.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <string.h>

#define REQUIRE(x) do { if (!(x)) { \
    fprintf(stderr, "reference guard check failed at line %d\n", __LINE__); \
    return 1; \
} } while (0)

static int exercise(ggml_backend_t backend, bool matrix) {
    struct ggml_init_params params = {
        .mem_size = 1024 * 1024,
        .mem_buffer = NULL,
        .no_alloc = true,
    };
    struct ggml_context *ctx = ggml_init(params);
    REQUIRE(ctx);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
    struct ggml_tensor *out = matrix ? ggml_mul_mat(ctx, a, b)
                                     : ggml_add(ctx, a, b);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer);
    const float av[4] = {2, 2, 2, 2};
    const float bv[4] = {3, 3, 3, 3};
    const float sentinel[4] = {-99, -99, -99, -99};
    float result[4] = {0};
    ggml_backend_tensor_set(a, av, 0, sizeof(av));
    ggml_backend_tensor_set(b, bv, 0, sizeof(bv));
    ggml_backend_tensor_set(out, sentinel, 0, sizeof(sentinel));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    REQUIRE(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    REQUIRE(memcmp(result, sentinel, sizeof(result)) == 0);

    ggml_backend_graph_plan_t plan = ggml_backend_graph_plan_create(backend, graph);
    REQUIRE(plan);
    REQUIRE(ggml_backend_graph_plan_compute(backend, plan) == GGML_STATUS_FAILED);
    ggml_backend_graph_plan_free(backend, plan);
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    REQUIRE(memcmp(result, sentinel, sizeof(result)) == 0);

    /* Exercise the same scheduler entrypoint used by the reference. A graph
     * that lands on the CPU must fail, never produce a plausible result. */
    ggml_backend_t backends[] = {backend};
    ggml_backend_sched_t sched = ggml_backend_sched_new(
        backends, NULL, 1, 2048, false, true);
    REQUIRE(sched);
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    REQUIRE(memcmp(result, sentinel, sizeof(result)) == 0);
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return 0;
}

int main(void) {
    /* Explicit registration is metadata only; all devices are masked by the
     * test launcher and this fixture uses a CPU-only reference build. */
    ggml_backend_load_all();
    REQUIRE(!lie_reference_cpu_guard_intact());
    REQUIRE(lie_reference_cpu_guard_install());
    REQUIRE(lie_reference_cpu_guard_intact());
    REQUIRE(!lie_reference_cpu_guard_install());
    REQUIRE(lie_reference_cpu_guard_intact());
    ggml_backend_dev_t device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    REQUIRE(device);
    ggml_backend_t first = ggml_backend_dev_init(device, NULL);
    ggml_backend_t second = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    REQUIRE(first && second);
    REQUIRE(exercise(first, false) == 0);
    REQUIRE(exercise(second, true) == 0);
    REQUIRE(lie_reference_cpu_guard_intact());
    struct lie_reference_cpu_guard_counts counts = lie_reference_cpu_guard_counts();
    REQUIRE(counts.backends_created == 2);
    REQUIRE(counts.direct_graphs_refused == 6);
    REQUIRE(counts.planned_graphs_refused == 2);
    ggml_backend_free(second);
    ggml_backend_free(first);
    puts("{\"passed\":true,\"CPU_backends_guarded\":2,\"direct_refusals\":6,"
         "\"planned_refusals\":2,\"sentinels_unchanged\":true,"
         "\"model_forward\":false,\"GPU_work\":false}");
    return 0;
}
