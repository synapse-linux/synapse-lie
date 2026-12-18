/* SPDX-License-Identifier: MIT */
/* Fixed synthetic BF16 operands for the actual guarded QSA launchers. */
#include "cuda_qsa_refine_arena.h"
#include "cuda_qsa_prefill_tile.h"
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

static void launch_tile(const fixture *f, uint32_t variants) {
    lie_error error = {0};
    check_status(lie_cuda_qsa_tile_enqueue(LIE_CUDA_QMM_PREFILL, variants,
        f->score.capacity, &f->score, &f->select, f->guard, &error), &error);
}

static void verify(cudaStream_t stream, uint32_t context, uint32_t capacity, uint32_t variants) {
    fixture f = make_fixture(stream, context, capacity, 1);
    output *expected = malloc(sizeof(*expected)), *actual = malloc(sizeof(*actual));
    REQUIRE(expected && actual);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    const uint32_t position = context - ROWS;
    reset_output(&f, position, 0);
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    if (variants) launch_tile(&f, variants);
    else launch(&f, 1);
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
/* Inspect the two kernel nodes, ignoring memset nodes and graph order.
 * Compare to a generic capture on the same buffers. A policy mask alone
 * cannot demonstrate that the native launcher did not fall back. */
typedef struct { const void *score, *select; unsigned score_blocks; } pair;

static pair kernel_pair(cudaGraph_t graph) {
    size_t count = 0;
    CUDA(cudaGraphGetNodes(graph, NULL, &count));
    cudaGraphNode_t nodes[8];
    REQUIRE(count <= sizeof(nodes) / sizeof(*nodes));
    CUDA(cudaGraphGetNodes(graph, nodes, &count));
    pair result = {0};
    for (size_t i = 0; i < count; ++i) {
        enum cudaGraphNodeType type;
        CUDA(cudaGraphNodeGetType(nodes[i], &type));
        if (type == cudaGraphNodeTypeMemset) continue;
        REQUIRE(type == cudaGraphNodeTypeKernel);
        struct cudaKernelNodeParams params = {0};
        CUDA(cudaGraphKernelNodeGetParams(nodes[i], &params));
        if (params.gridDim.y > 1u) {
            REQUIRE(!result.score);
            result.score = params.func;
            result.score_blocks = params.gridDim.x;
        } else {
            REQUIRE(!result.select && params.gridDim.x == ROWS);
            result.select = params.func;
        }
    }
    REQUIRE(result.score && result.select && result.score != result.select);
    return result;
}

static void verify_native(cudaStream_t stream, uint32_t context, uint32_t capacity,
                          uint32_t variant, int serial) {
    fixture f = make_fixture(stream, context, capacity, 0);
    const size_t score_bytes = (size_t)f.score.scores.bytes;
    output *expected = malloc(sizeof(*expected)), *actual = malloc(sizeof(*actual));
    void *expected_scores = malloc(score_bytes), *actual_scores = malloc(score_bytes);
    REQUIRE(expected && actual && expected_scores && actual_scores);
    const uint32_t position = context - ROWS;
    REQUIRE(!(variant & LIE_CUDA_QWEN4EXP_QSA_REFINE) || context < 131328u);
    reset_output(&f, position, 0);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_tile(&f, variant);
    CUDA(cudaStreamEndCapture(stream, &graph));
    if (serial) {
        cudaGraph_t control;
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(&f, 0);
        CUDA(cudaStreamEndCapture(stream, &control));
        const pair ref = kernel_pair(control), test = kernel_pair(graph);
        const unsigned width = variant && context >= 32768u && context <= 131072u
            ? (context < 98304u ? 16u : 32u) : 1u;
        const int use_register = variant && context >= 65792u && context <= 131072u;
        REQUIRE(ref.score_blocks == ROWS && test.score_blocks == ROWS / width);
        REQUIRE((test.score != ref.score) == (width != 1u));
        REQUIRE((test.select != ref.select) == use_register);
        CUDA(cudaGraphDestroy(control));
        printf("{\"event\":\"serial_graph\",\"context\":%u,\"score_width\":%u,"
               "\"register_select\":%d}\n", context, width, use_register);
    }
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    const uint32_t positions[] = {position, position, UINT32_MAX, position};
    const uint32_t guards[] = {0u, 1u, 0u, 0u};
    const uint32_t row_faults[] = {0u, LIE_QSA_POOL_UPSTREAM, LIE_QSA_POOL_POSITION, 0u};
    const uint32_t faults[] = {0u, LIE_QSA_UPSTREAM_FAULT,
        LIE_QSA_UPSTREAM_FAULT | LIE_QSA_POSITION_FAULT, 0u};
    for (size_t i = 0; i < sizeof(guards) / sizeof(*guards); ++i) {
        if (i == 3) CUDA(cudaMemset(f.score.pooled.data, 0, (size_t)f.score.pooled.bytes));
        reset_output(&f, positions[i], guards[i]);
        launch(&f, 0);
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
    free(expected_scores);
    free(actual_scores);
    free(expected);
    free(actual);
    drop_fixture(&f);
}

#if LIE_SPARK_QSA_NATIVE_SCORE && LIE_SPARK_QSA_NATIVE_SELECT
static void verify_serial(cudaStream_t stream) {
    const uint32_t depths[] = {32512u, 32768u, 65536u, 65792u, 98048u,
                                98304u, 131072u, 131328u, 261888u};
    int device;
    struct cudaDeviceProp prop = {0};
    CUDA(cudaGetDevice(&device));
    CUDA(cudaGetDeviceProperties(&prop, device));
    const uint32_t native = LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE |
                            LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT;
    for (size_t i = 0; i < sizeof(depths) / sizeof(*depths); ++i) {
        const uint32_t context = depths[i], capacity = CAPACITY;
        uint32_t variants = 0;
        for (uint32_t slots = 1u; slots <= 8u; ++slots) {
            const int enabled = slots == 1u || LIE_SPARK_QSA_MULTISLOT_PREFILL;
            const uint32_t mask = lie_cuda_qsa_native_prefill_variants(prop.major,
                prop.minor, prop.multiProcessorCount, slots, 8u, ROWS, capacity);
            const int refine = lie_cuda_qsa_refine_geometry(slots, 8u, ROWS, capacity);
            REQUIRE(mask == (enabled ? native : 0u) && refine == enabled);
            REQUIRE(lie_cuda_qsa_window_variants(LIE_CUDA_QMM_DECODE, mask, refine) == 0u);
            variants = lie_cuda_qsa_window_variants(LIE_CUDA_QMM_PREFILL, mask, refine);
            REQUIRE(variants == (enabled ? native | LIE_CUDA_QWEN4EXP_QSA_REFINE : 0u));
        }
        /* The last iteration binds the eight-slot policy to one 256-row tile.
         * No eight-session model state is allocated by this fixture. */
        if (variants && context >= 131328u) verify(stream, context, capacity, variants);
        else verify_native(stream, context, capacity, variants, 1);
    }
    printf("{\"event\":\"serial_policy\",\"slots\":8,\"enabled\":%d,"
           "\"decode_mask\":0,\"sms\":%d}\n", LIE_SPARK_QSA_MULTISLOT_PREFILL,
           prop.multiProcessorCount);
}
#endif
#endif

int main(int argc, char **argv) {
    int native = 0, serial = 0;
#if LIE_SPARK_QSA_NATIVE_SCORE && LIE_SPARK_QSA_NATIVE_SELECT
    serial = argc == 2 && !strcmp(argv[1], "--serial-prefill");
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    native = argc == 2 && !strcmp(argv[1], "--native-prefill");
#endif
    if (!native && !serial && argc != 1 && (argc != 3 ||
        (strcmp(argv[1], "control") && strcmp(argv[1], "refine")) ||
        (strcmp(argv[2], "131328") && strcmp(argv[2], "261888")))) {
        fputs("Usage: test-spark-qsa-deep-refine [control|refine 131328|261888"
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
              " | --native-prefill"
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE && LIE_SPARK_QSA_NATIVE_SELECT
              " | --serial-prefill"
#endif
              "]\n", stderr);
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
#if LIE_SPARK_QSA_NATIVE_SCORE && LIE_SPARK_QSA_NATIVE_SELECT
    if (serial) {
        verify_serial(stream);
        CUDA(cudaStreamDestroy(stream));
        return 0;
    }
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    if (native) {
        const uint32_t mask = lie_cuda_qsa_native_prefill_variants(12u, 1u, 48u, 1u, 8u, 256u, CAPACITY);
        REQUIRE(mask != 0u);
        const uint32_t depths[] = {65536u, 65792u, 98304u, 131072u, 131328u};
        for (size_t i = 0; i < sizeof(depths) / sizeof(*depths); ++i) {
            const uint32_t capacity = depths[i] == 131072u ? 131105u : CAPACITY;
            for (uint32_t bit = LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE;
                 bit <= LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT; bit *= 2u)
                if (mask & bit) verify_native(stream, depths[i], capacity, bit, 0);
        }
        CUDA(cudaStreamDestroy(stream));
        return 0;
    }
#endif
    if (argc == 1) {
        verify(stream, 131328u, CAPACITY, 0u);
        verify(stream, 131328u, 131329u, 0u);
        verify(stream, 261888u, CAPACITY, 0u);
    } else {
        const uint32_t context = !strcmp(argv[2], "131328") ? 131328u : 261888u;
        profile(stream, context, !strcmp(argv[1], "refine"));
    }
    CUDA(cudaStreamDestroy(stream));
    return 0;
}
