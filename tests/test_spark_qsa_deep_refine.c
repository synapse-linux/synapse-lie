/* SPDX-License-Identifier: MIT */
/* Fixed synthetic BF16 operands for the actual guarded QSA launchers. */
#include "cuda_qsa_refine_arena.h"
#include "cuda_qsa_prefill_variants.h"
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS = 256, CAPACITY = 262144, BUDGET = 2048, RATIO = 4,
       ID_WIDTH = BUDGET + RATIO };

typedef struct {
    lie_cuda_qsa_score_args score;
    lie_cuda_qsa_select_args select;
    lie_cuda_qsa_refine_args refine;
    lie_cuda_span guard;
} fixture;

typedef struct {
    uint32_t ids[ROWS][ID_WIDTH];
    uint32_t counts[ROWS], sparse[ROWS], status[ROWS], score_status[ROWS];
} output;

#define REQUIRE(cond) do { if (!(cond)) { \
    fprintf(stderr, "QSA check failed at %d: %s\n", __LINE__, #cond); exit(1); \
} } while (0)
#define CUDA(call) do { cudaError_t code = (call); if (code != cudaSuccess) { \
    fprintf(stderr, "CUDA failure at %d: %s\n", __LINE__, cudaGetErrorString(code)); exit(1); \
} } while (0)

static void check_status(lie_status status, const lie_error *error) {
    if (status != LIE_OK) {
        fprintf(stderr, "QSA status %d: %s\n", status, error->message);
        exit(1);
    }
}

static lie_cuda_span allocate(uint64_t bytes) {
    void *data = NULL;
    CUDA(cudaMalloc(&data, (size_t)bytes));
    return (lie_cuda_span){data, bytes};
}

static void fill_bf16(lie_cuda_span span, uint32_t seed) {
    uint16_t *values = malloc((size_t)span.bytes);
    REQUIRE(values);
    for (size_t i = 0; i < span.bytes / sizeof(*values); ++i) {
        /* Fixed finite BF16, using the same unsigned mixer as the retained
         * native refinement fixtures. */
        uint32_t x = (uint32_t)i + seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        values[i] = (uint16_t)((x & 0x807fu) | ((120u + (x >> 24) % 13u) << 7));
    }
    CUDA(cudaMemcpy(span.data, values, (size_t)span.bytes, cudaMemcpyHostToDevice));
    free(values);
}

static fixture make_fixture(cudaStream_t stream, uint32_t context, uint32_t capacity, int refine) {
    fixture f = {
        .score = {.abi_version = LIE_CUDA_QSA_SCORE_ABI,
                  .struct_bytes = sizeof(lie_cuda_qsa_score_args), .rows = ROWS,
                  .capacity = capacity, .context = context, .budget = BUDGET,
                  .epsilon = 1e-6f, .stream = stream},
        .select = {.abi_version = LIE_CUDA_QSA_ABI,
                   .struct_bytes = sizeof(lie_cuda_qsa_select_args), .rows = ROWS,
                   .capacity = capacity, .context = context, .budget = BUDGET,
                   .ratio = RATIO, .stream = stream},
    };
    lie_error error = {0};
    lie_cuda_qsa_score_sizes score;
    lie_cuda_qsa_select_sizes select;
    check_status(lie_cuda_qsa_score_layout(&f.score, &score, &error), &error);
    check_status(lie_cuda_qsa_select_layout(&f.select, &select, &error), &error);
    uint64_t arena = score.scores;
    if(refine)
        check_status(lie_cuda_qsa_refine_arena_layout(&f.score, &f.select, &arena, &error), &error);
    f.score.keys = allocate(score.keys);
    f.score.scale = allocate(score.scale);
    f.score.inv_freq = allocate(score.inv_freq);
    f.score.pooled = allocate(score.pooled);
    f.score.queries = allocate(score.queries);
    f.score.pool_status = allocate(score.pool_status);
    f.score.row_status = allocate(score.row_status);
    f.score.position = f.select.position = allocate(score.position);
    f.score.scores = f.select.scores = allocate(arena);
    f.select.ids = allocate(select.ids);
    f.select.counts = allocate(select.counts);
    f.select.sparse = allocate(select.sparse);
    f.select.status = allocate(select.status);
    f.guard = allocate(sizeof(uint32_t));
    fill_bf16(f.score.pooled, 417u * 0x9e3779b9u);
    fill_bf16(f.score.queries, 417u * 0x85ebca6bu);
    CUDA(cudaMemset(f.score.pool_status.data, 0, (size_t)score.pool_status));
    if(refine)
        check_status(lie_cuda_qsa_refine_arena_bind(&f.score, &f.select, f.guard, &f.refine, &error), &error);
    return f;
}

static void drop_fixture(fixture *f) {
    const lie_cuda_span loans[] = {
        f->score.keys, f->score.scale, f->score.inv_freq, f->score.pooled,
        f->score.queries, f->score.pool_status, f->score.row_status,
        f->score.position, f->score.scores, f->select.ids, f->select.counts,
        f->select.sparse, f->select.status, f->guard,
    };
    for (size_t i = 0; i < sizeof(loans) / sizeof(*loans); ++i)
        CUDA(cudaFree(loans[i].data));
}

static void reset_output(const fixture *f, uint32_t position, uint32_t guard) {
    const lie_cuda_span clear[] = {
        f->score.scores, f->score.row_status, f->select.ids, f->select.counts,
        f->select.sparse, f->select.status,
    };
    cudaStream_t stream = f->score.stream;
    for (size_t i = 0; i < sizeof(clear) / sizeof(*clear); ++i)
        CUDA(cudaMemsetAsync(clear[i].data, 0xa5, (size_t)clear[i].bytes, stream));
    CUDA(cudaMemcpyAsync(f->score.position.data, &position, sizeof(position), cudaMemcpyHostToDevice, stream));
    CUDA(cudaMemcpyAsync(f->guard.data, &guard, sizeof(guard), cudaMemcpyHostToDevice, stream));
    CUDA(cudaStreamSynchronize(stream));
}

static void launch(const fixture *f, int refine) {
    lie_error error = {0};
    if (refine) {
        check_status(lie_cuda_qsa_refine_enqueue(&f->refine, &error), &error);
        return;
    }
    check_status(lie_cuda_qsa_rows_storage_guarded_enqueue(&f->score, f->score.capacity,
        f->guard, &error), &error);
    check_status(lie_cuda_qsa_select_guarded_enqueue(&f->select, f->score.pool_status,
        f->score.row_status, &error), &error);
}

static void read_output(const fixture *f, output *result) {
    CUDA(cudaStreamSynchronize(f->score.stream));
    CUDA(cudaMemcpy(result->ids, f->select.ids.data, sizeof(result->ids), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(result->counts, f->select.counts.data, sizeof(result->counts), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(result->sparse, f->select.sparse.data, sizeof(result->sparse), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(result->status, f->select.status.data, sizeof(result->status), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(result->score_status, f->score.row_status.data, sizeof(result->score_status), cudaMemcpyDeviceToHost));
}

static void check_output(const output *result, uint32_t position, uint32_t score_fault, uint32_t fault) {
    for (uint32_t row = 0; row < ROWS; ++row) {
        REQUIRE(result->status[row] == fault);
        REQUIRE(result->score_status[row] == score_fault);
        const uint32_t end = fault ? 0u : position + row + 1;
        const uint32_t count = fault ? 0u : BUDGET + end % RATIO;
        REQUIRE(result->counts[row] == count);
        REQUIRE(result->sparse[row] == (fault ? 0u : 1u));
        for (uint32_t i = 0; i < count; ++i) {
            REQUIRE(result->ids[row][i] < end);
            if (i) REQUIRE(result->ids[row][i - 1] < result->ids[row][i]);
        }
        for (uint32_t i = count; i < ID_WIDTH; ++i)
            REQUIRE(result->ids[row][i] == 0xa5a5a5a5u);
    }
}

static void verify(cudaStream_t stream, uint32_t context, uint32_t capacity) {
    fixture f = make_fixture(stream, context, capacity, 1);
    output *expected = malloc(sizeof(*expected)), *actual = malloc(sizeof(*actual));
    REQUIRE(expected && actual);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    const uint32_t position = context - ROWS;
    reset_output(&f, position, 0);
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(&f, 1);
    CUDA(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    CUDA(cudaGraphGetNodes(graph, NULL, &nodes));
    REQUIRE(nodes == 7u);
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    const uint32_t positions[] = {position, position, UINT32_MAX, position};
    const uint32_t guards[] = {0, 1, 0, 0};
    const uint32_t row_faults[] = {0, LIE_QSA_POOL_UPSTREAM, LIE_QSA_POOL_POSITION, 0};
    const uint32_t join_faults[] = {0, LIE_QSA_UPSTREAM_FAULT,
                                  LIE_QSA_POSITION_FAULT | LIE_QSA_UPSTREAM_FAULT, 0};
    unsigned fast_rows = 0;
    for (size_t i = 0; i < sizeof(positions) / sizeof(*positions); ++i) {
        reset_output(&f, positions[i], guards[i]);
        launch(&f, 0);
        read_output(&f, expected);
        check_output(expected, positions[i], row_faults[i], join_faults[i]);
        reset_output(&f, positions[i], guards[i]);
        CUDA(cudaGraphLaunch(executable, stream));
        read_output(&f, actual);
        check_output(actual, positions[i], row_faults[i], join_faults[i]);
        REQUIRE(memcmp(expected, actual, sizeof(*expected)) == 0);
        if (i == 0) {
            uint32_t routes[ROWS];
            CUDA(cudaMemcpy(routes, f.refine.routes.data, sizeof(routes), cudaMemcpyDeviceToHost));
            for (size_t row = 0; row < ROWS; ++row) {
                REQUIRE(routes[row] == 1u || routes[row] == 2u);
                fast_rows += routes[row] == 1u;
            }
        }
    }
    printf("{\"event\":\"exact_refine\",\"context\":%u,\"capacity\":%u,\"rows\":%u,"
           "\"graph_nodes\":%zu,\"replays\":4,\"fast_rows\":%u,\"status_and_ids_exact\":true}\n",
           context, capacity, ROWS, nodes, fast_rows);
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    free(expected);
    free(actual);
    drop_fixture(&f);
}

static void profile(cudaStream_t stream, uint32_t context, int refine) {
    fixture f = make_fixture(stream, context, CAPACITY, 1);
    output *actual = malloc(sizeof(*actual));
    REQUIRE(actual);
    const uint32_t position = context - ROWS;
    reset_output(&f, position, 0);
    launch(&f, refine);
    CUDA(cudaStreamSynchronize(stream));

    reset_output(&f, position, 0);
    CUDA(cudaProfilerStart());
    launch(&f, refine);
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaProfilerStop());
    read_output(&f, actual);
    check_output(actual, position, 0, 0);
    printf("{\"event\":\"profile_refine\",\"context\":%u,\"rows\":%u,\"refine\":%d}\n",
           context, ROWS, refine);
    free(actual);
    drop_fixture(&f);
}

#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
static void launch_native(const fixture *f, uint32_t variant) {
    lie_error error = {0};
#if LIE_SPARK_QSA_NATIVE_SCORE
    if(variant==LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE) {
        check_status(lie_cuda_qsa_fullwarp_rows_enqueue(&f->score, f->score.capacity, f->guard, &error), &error);
        check_status(lie_cuda_qsa_select_guarded_enqueue(&f->select, f->score.pool_status,
            f->score.row_status, &error), &error);
        return;
    }
#endif
#if LIE_SPARK_QSA_NATIVE_SELECT
    if(variant==LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT) {
        check_status(lie_cuda_qsa_rows_storage_guarded_enqueue(&f->score, f->score.capacity,
            f->guard, &error), &error);
        check_status(lie_cuda_qsa_register_select_enqueue(&f->select, f->score.pool_status,
            f->score.row_status, &error), &error);
        return;
    }
#endif
    REQUIRE(variant==0u);
    launch(f, 0);
}

static void verify_native(cudaStream_t stream, uint32_t context, uint32_t mask) {
    const uint32_t capacity = context == 131072u ? 131105u : CAPACITY;
    fixture f = make_fixture(stream, context, capacity, 0);
    const size_t score_bytes = (size_t)f.score.scores.bytes;
    output *expected = malloc(sizeof(*expected)), *actual = malloc(sizeof(*actual));
    void *expected_scores = malloc(score_bytes), *actual_scores = malloc(score_bytes);
    REQUIRE(expected && actual && expected_scores && actual_scores);
    const uint32_t position = context - ROWS;
    for (uint32_t variant = LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE;
         variant <= LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT; variant *= 2u) {
        if (!(mask & variant)) continue;
        reset_output(&f, position, 0);
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_native(&f, variant);
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiate(&executable, graph, 0));
        const uint32_t positions[] = {position, position, UINT32_MAX, position};
        const uint32_t guards[] = {0u, 1u, 0u, 0u};
        const uint32_t row_faults[] = {0u, LIE_QSA_POOL_UPSTREAM, LIE_QSA_POOL_POSITION, 0u};
        const uint32_t faults[] = {0u, LIE_QSA_UPSTREAM_FAULT,
            LIE_QSA_UPSTREAM_FAULT | LIE_QSA_POSITION_FAULT, 0u};
        for (size_t i = 0; i < sizeof(guards) / sizeof(*guards); ++i) {
            if (i == 3) CUDA(cudaMemset(f.score.pooled.data, 0, (size_t)f.score.pooled.bytes));
            reset_output(&f, positions[i], guards[i]);
            launch_native(&f, 0u);
            read_output(&f, expected);
            CUDA(cudaMemcpy(expected_scores, f.score.scores.data, score_bytes, cudaMemcpyDeviceToHost));
            reset_output(&f, positions[i], guards[i]);
            CUDA(cudaGraphLaunch(executable, stream));
            read_output(&f, actual);
            CUDA(cudaMemcpy(actual_scores, f.score.scores.data, score_bytes, cudaMemcpyDeviceToHost));
            check_output(actual, positions[i], row_faults[i], faults[i]);
            REQUIRE(memcmp(expected, actual, sizeof(*expected)) == 0);
            REQUIRE(memcmp(expected_scores, actual_scores, score_bytes) == 0);
            if (i == 3) fill_bf16(f.score.pooled, 417u * 0x9e3779b9u);
        }
        CUDA(cudaGraphExecDestroy(executable));
        CUDA(cudaGraphDestroy(graph));
        printf("{\"event\":\"exact_native_qsa\",\"context\":%u,\"capacity\":%u,"
               "\"variant\":%u,\"replays\":4,\"score_bytes\":%zu}\n",
               context, capacity, variant, score_bytes);
    }
    free(expected_scores);
    free(actual_scores);
    free(expected);
    free(actual);
    drop_fixture(&f);
}
#endif

int main(int argc, char **argv) {
    int native = 0;
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    native = argc == 2 && !strcmp(argv[1], "--native-prefill");
#endif
    if (!native && argc != 1 && (argc != 3 ||
        (strcmp(argv[1], "control") && strcmp(argv[1], "refine")) ||
        (strcmp(argv[2], "131328") && strcmp(argv[2], "261888")))) {
        fputs("Usage: test-spark-qsa-deep-refine [control|refine 131328|261888]\n", stderr);
        return 2;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    uint32_t available = 0;
    lie_error error = {0};
    check_status(lie_cuda_qsa_refine_prepare(&available, &error), &error);
    if (!available) return 77;
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    if(native) {
        const uint32_t mask = lie_cuda_qsa_native_prefill_variants(12u, 1u, 48u, 1u, 8u, 256u, CAPACITY);
        REQUIRE(mask != 0u);
        verify_native(stream, 65536u, mask);
        verify_native(stream, 65792u, mask);
        verify_native(stream, 98304u, mask);
        verify_native(stream, 131072u, mask);
        verify_native(stream, 131328u, mask);
        CUDA(cudaStreamDestroy(stream));
        return 0;
    }
#endif
    if (argc == 1) {
        verify(stream, 131328u, CAPACITY);
        verify(stream, 131328u, 131329u);
        verify(stream, 261888u, CAPACITY);
    } else {
        const uint32_t context = !strcmp(argv[2], "131328") ? 131328u : 261888u;
        profile(stream, context, !strcmp(argv[1], "refine"));
    }
    CUDA(cudaStreamDestroy(stream));
    return 0;
}
