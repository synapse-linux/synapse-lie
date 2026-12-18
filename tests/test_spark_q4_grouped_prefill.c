/* SPDX-License-Identifier: MIT */
/* Fixed encoded operands for the direct and grouped original-Q4 GPU leaves. */
#include "cuda_qwen4exp_q4_experts_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROUTES = 11, EXPERTS = 512, HIDDEN = 2560, WIDTH = 640 };

#define REQUIRE(condition) do { if (!(condition)) { \
    fprintf(stderr, "Q4 fixed-operands check at line %d: %s\n", __LINE__, #condition); exit(1); \
} } while (0)
#define CUDA(call) do { cudaError_t code = (call); if (code != cudaSuccess) { \
    fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(code)); exit(1); \
} } while (0)

static void check_status(lie_status status, const lie_error *error) {
    if (status != LIE_OK) {
        fprintf(stderr, "Q4 submission status %d: %s\n", status, error->message);
        exit(1);
    }
}

static lie_cuda_span allocate(uint64_t bytes) {
    void *data = NULL;
    if (bytes) CUDA(cudaMalloc(&data, (size_t)bytes));
    return (lie_cuda_span){data, bytes};
}

static lie_cuda_qwen4exp_tensor_view view(uint32_t type, uint64_t k, uint64_t n) {
    return (lie_cuda_qwen4exp_tensor_view){.type = type, .rank = 3,
        .dimensions = {k, n, EXPERTS}};
}

static uint32_t mix(uint32_t state) {
    state ^= state >> 16;
    state *= UINT32_C(0x7feb352d);
    state ^= state >> 15;
    state *= UINT32_C(0x846ca68b);
    return state ^ (state >> 16);
}

static void fill_weights(lie_cuda_span buffer, int q4, uint32_t seed, bool normal_mx) {
    const unsigned block = q4 ? 144 : 17;
    const size_t expert_bytes = buffer.bytes / EXPERTS;
    uint8_t *bytes = malloc(expert_bytes);
    REQUIRE(bytes);
    for (unsigned expert = 0; expert < EXPERTS; ++expert) {
        for (size_t offset = 0; offset < expert_bytes; offset += block) {
            const uint32_t base = mix(seed + (uint32_t)offset + expert * 9109u);
            for (unsigned i = 0; i < block; ++i)
                bytes[offset + i] = (uint8_t)mix(base + i);
            if (q4) {
                bytes[offset + 1] = 0x18;
                bytes[offset + 3] = 0x17;
            } else {
                /* Include E8M0-half's two special exponents alongside normals. */
                bytes[offset] = !normal_mx && base % 23 < 2 ? (uint8_t)(base % 23) :
                    (uint8_t)(114u + base % 10u);
            }
        }
        CUDA(cudaMemcpy((uint8_t *)buffer.data + expert * expert_bytes, bytes,
                        expert_bytes, cudaMemcpyHostToDevice));
    }
    free(bytes);
}

static void fill_activations(lie_cuda_span x) {
    uint16_t *values = malloc(x.bytes);
    REQUIRE(values);
    for (size_t i = 0; i < x.bytes / 2; ++i) {
        const uint32_t sample = mix((uint32_t)i + 71);
        values[i] = (uint16_t)((sample & 0x807fu) | ((118u + sample % 8u) << 7));
    }
    CUDA(cudaMemcpy(x.data, values, x.bytes, cudaMemcpyHostToDevice));
    free(values);
}

static int32_t *fill_ids(lie_cuda_span ids, unsigned rows) {
    int32_t *host = malloc(ids.bytes);
    REQUIRE(host);
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned slot = 0; slot < ROUTES - 1; ++slot) {
            /* Odd stride ensures distinct picks within a token. The short
             * case has asymmetric tails. The long case uses all 512 experts. */
            host[row * ROUTES + slot] = rows < 32 ? (int)((row + slot * 5u) % 17u) :
                (int)((mix(row + 23u) + slot * 17u) & (EXPERTS - 1u));
        }
        host[row * ROUTES + ROUTES - 1] = EXPERTS;
    }
    CUDA(cudaMemcpy(ids.data, host, ids.bytes, cudaMemcpyHostToDevice));
    return host;
}

static lie_cuda_expert_plan make_plan(const lie_cuda_qwen4exp_q4_experts_args *a,
                                     lie_cuda_expert_plan_sizes *sizes) {
    lie_cuda_expert_plan plan = {.abi_version = LIE_CUDA_EXPERT_ABI,
        .struct_bytes = sizeof(plan), .rows = a->rows, .slots = ROUTES,
        .experts = EXPERTS + 1, .prefill = 1, .stream = a->stream,
        .picks = a->expert_ids, .route_tile = 16};
    REQUIRE(lie_cuda_expert_plan_layout(&plan, sizes, NULL) == LIE_OK);
    plan.members = allocate(sizes->members_bytes);
    plan.items = allocate(sizes->items_bytes);
    plan.counts = allocate(sizes->counts_bytes);
    plan.rank = allocate(sizes->rank_bytes);
    plan.hist = allocate(sizes->hist_bytes);
    return plan;
}

static void launch(const lie_cuda_qwen4exp_q4_experts_args *a,
                   const lie_cuda_expert_plan *plan, uint32_t max_items) {
    lie_error error = {0};
    if (!plan) {
        check_status(lie_cuda_qwen4exp_q4_experts_enqueue(a, &error), &error);
        return;
    }
    check_status(lie_cuda_experts_route_enqueue(plan, &error), &error);
    check_status(lie_cuda_qwen4exp_q4_experts_enqueue_grouped(a, plan, max_items, &error), &error);
}

static float timed(const lie_cuda_qwen4exp_q4_experts_args *a, const lie_cuda_expert_plan *plan,
                   uint32_t max_items, cudaEvent_t begin, cudaEvent_t end) {
    CUDA(cudaEventRecord(begin, a->stream));
    launch(a, plan, max_items);
    CUDA(cudaEventRecord(end, a->stream));
    CUDA(cudaEventSynchronize(end));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, begin, end));
    REQUIRE(ms > 0);
    return ms;
}

static uint64_t compare(lie_cuda_span reference, lie_cuda_span grouped, const int32_t *ids,
                        size_t columns) {
    uint16_t *a = malloc(reference.bytes), *b = malloc(grouped.bytes);
    REQUIRE(a && b && reference.bytes == grouped.bytes);
    CUDA(cudaMemcpy(a, reference.data, reference.bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(b, grouped.data, grouped.bytes, cudaMemcpyDeviceToHost));
    uint64_t nonzero = 0;
    for (size_t i = 0; i < reference.bytes / 2; ++i) {
        if (a[i] != b[i] || (a[i] & 0x7f80u) == 0x7f80u) {
            fprintf(stderr, "Q4 word %zu differs: %04x versus %04x\n", i, a[i], b[i]);
            exit(1);
        }
        if (ids[i / columns] == EXPERTS) REQUIRE(a[i] == 0);
        nonzero += a[i] != 0;
    }
    REQUIRE(nonzero > 0);
    free(b);
    free(a);
    return reference.bytes / 2;
}

static float wide_bf16(uint16_t word) {
    uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static bool within_down_tolerance(float expected, float actual) {
    return isfinite(expected) && isfinite(actual) &&
        fabsf(expected - actual) <= 1e-5f + 0.008f * fabsf(expected);
}

static void report_mma_operands(const lie_cuda_qwen4exp_q4_experts_args *reference,
                                size_t pair, size_t channel, int32_t expert) {
    uint8_t weights[WIDTH / 32 * 17];
    uint16_t activation[WIDTH];
    const uint8_t *encoded = reference->down.encoded.data;
    const uint16_t *activations = reference->activations.data;
    fprintf(stderr, "Q4 MMA operands pair=%zu channel=%zu expert=%d\n", pair, channel, expert);
    if (expert < 0 || expert >= EXPERTS) return;
    CUDA(cudaMemcpy(weights, encoded + ((size_t)expert * HIDDEN + channel) * sizeof(weights),
                    sizeof(weights), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(activation, activations + pair * WIDTH,
                    sizeof(activation), cudaMemcpyDeviceToHost));
    fputs("MXFP4 ", stderr);
    for (size_t i = 0; i < sizeof(weights); ++i) fprintf(stderr, "%02x", weights[i]);
    fputs("\nBF16 ", stderr);
    for (size_t i = 0; i < WIDTH; ++i) fprintf(stderr, "%04x", activation[i]);
    fputc('\n', stderr);
}

static void compare_mma(const lie_cuda_qwen4exp_q4_experts_args *reference,
                        lie_cuda_span grouped, const int32_t *ids, int32_t fallback_expert) {
    uint16_t *a = malloc(reference->output.bytes), *b = malloc(grouped.bytes);
    REQUIRE(a && b && reference->output.bytes == grouped.bytes);
    CUDA(cudaMemcpy(a, reference->output.data, reference->output.bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(b, grouped.data, grouped.bytes, cudaMemcpyDeviceToHost));
    REQUIRE(!within_down_tolerance(1.f, .98f) && !within_down_tolerance(0.f, NAN));
    uint64_t distinct = 0, fallback_words = 0;
    float max_abs = 0;
    for (size_t i = 0; i < grouped.bytes / 2; ++i) {
        const int32_t expert = ids[i / HIDDEN];
        if (expert == EXPERTS) REQUIRE(a[i] == 0 && b[i] == 0);
        if (expert == fallback_expert && i % HIDDEN < 16) {
            REQUIRE(a[i] == b[i]);
            ++fallback_words;
        }
        const float expect = wide_bf16(a[i]), actual = wide_bf16(b[i]);
        if (!within_down_tolerance(expect, actual)) {
            fprintf(stderr, "Q4 MMA word %zu differs: %04x versus %04x (%g versus %g)\n",
                i, a[i], b[i], expect, actual);
            report_mma_operands(reference, i / HIDDEN, i % HIDDEN, expert);
            exit(1);
        }
        distinct += a[i] != b[i];
        max_abs = fmaxf(max_abs, fabsf(expect - actual));
    }
    if (fallback_expert >= 0) REQUIRE(fallback_words >= 16);
    printf("{\"checked_down_words\":%llu,\"different_words\":%llu,"
           "\"exact_fallback_words\":%llu,\"max_abs\":%.9g}\n",
        (unsigned long long)(grouped.bytes / 2), (unsigned long long)distinct,
        (unsigned long long)fallback_words, max_abs);
    free(b);
    free(a);
}

static void check_guard(const lie_cuda_qwen4exp_q4_experts_args *a,
                        const lie_cuda_expert_plan *plan, uint32_t max_items,
                        uint32_t expected_status) {
    const lie_cuda_span guarded[] = {a->activations, a->output};
    for (size_t i = 0; i < sizeof(guarded) / sizeof(*guarded); ++i)
        CUDA(cudaMemsetAsync(guarded[i].data, 0xa5, guarded[i].bytes, a->stream));
    launch(a, plan, max_items);
    CUDA(cudaStreamSynchronize(a->stream));
    uint32_t status = 0;
    CUDA(cudaMemcpy(&status, a->status.data, sizeof(status), cudaMemcpyDeviceToHost));
    REQUIRE(status == expected_status);
    for (size_t i = 0; i < sizeof(guarded) / sizeof(*guarded); ++i) {
        uint16_t *poison = malloc(guarded[i].bytes);
        REQUIRE(poison);
        CUDA(cudaMemcpy(poison, guarded[i].data, guarded[i].bytes, cudaMemcpyDeviceToHost));
        for (size_t word = 0; word < guarded[i].bytes / sizeof(*poison); ++word)
            REQUIRE(poison[word] == 0xa5a5u);
        free(poison);
    }
}

static void run(const lie_cuda_qwen4exp_q4_experts_args *weights, unsigned rows, bool mma) {
    lie_cuda_qwen4exp_q4_experts_args direct = *weights, grouped;
    lie_cuda_qwen4exp_q4_experts_sizes sizes;
    direct.rows = rows;
    REQUIRE(lie_cuda_qwen4exp_q4_experts_plan(&direct, &sizes, NULL) == LIE_OK);
    direct.x = allocate(sizes.input_bytes);
    direct.expert_ids = allocate(sizes.id_bytes);
    direct.status = allocate(sizes.status_bytes);
    direct.activations = allocate(sizes.activation_bytes);
    direct.output = allocate(sizes.output_bytes);
    grouped = direct;
    grouped.status = allocate(sizes.status_bytes);
    grouped.activations = allocate(sizes.activation_bytes);
    grouped.output = allocate(sizes.output_bytes);
    fill_activations(direct.x);
    int32_t *ids = fill_ids(direct.expert_ids, rows);
    lie_cuda_expert_plan_sizes route_sizes;
    lie_cuda_expert_plan plan = make_plan(&direct, &route_sizes);
    CUDA(cudaDeviceSynchronize());
    const lie_cuda_span outputs[] = {direct.activations, direct.output, grouped.activations, grouped.output};
    for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); ++i)
        CUDA(cudaMemsetAsync(outputs[i].data, 0xff, outputs[i].bytes, direct.stream));
    launch(&direct, NULL, 0);
    launch(&grouped, &plan, route_sizes.max_items);
    CUDA(cudaStreamSynchronize(direct.stream));
    uint32_t status = 0;
    CUDA(cudaMemcpy(&status, direct.status.data, sizeof(status), cudaMemcpyDeviceToHost));
    REQUIRE(status == 0);
    CUDA(cudaMemcpy(&status, grouped.status.data, sizeof(status), cudaMemcpyDeviceToHost));
    REQUIRE(status == 0);
    uint64_t words = compare(direct.activations, grouped.activations, ids, WIDTH);
    if (mma) compare_mma(&direct, grouped.output, ids, -1);
    else words += compare(direct.output, grouped.output, ids, HIDDEN);
    printf("{\"rows\":%u,\"exact_bf16_words\":%llu}\n", rows, (unsigned long long)words);

    if (mma) {
        /* One subnormal block forces the reached expert's first output tile
         * through the existing scalar reduction, including all of its rows. */
        const size_t expert_bytes = weights->down.encoded.bytes / EXPERTS;
        uint8_t *block = (uint8_t *)weights->down.encoded.data + ids[0] * expert_bytes;
        const uint8_t subnormal[] = {0, 0x11};
        CUDA(cudaMemcpy(block, subnormal, sizeof(subnormal), cudaMemcpyHostToDevice));
        launch(&direct, NULL, 0);
        launch(&grouped, &plan, route_sizes.max_items);
        CUDA(cudaStreamSynchronize(direct.stream));
        CUDA(cudaMemcpy(&status, direct.status.data, sizeof(status), cudaMemcpyDeviceToHost));
        REQUIRE(status == 0);
        CUDA(cudaMemcpy(&status, grouped.status.data, sizeof(status), cudaMemcpyDeviceToHost));
        REQUIRE(status == 0);
        compare_mma(&direct, grouped.output, ids, ids[0]);
    }

    if (rows >= 512 && !mma) {
        cudaEvent_t begin, end;
        CUDA(cudaEventCreate(&begin));
        CUDA(cudaEventCreate(&end));
        float control_a = timed(&direct, NULL, 0, begin, end);
        float grouped_a = timed(&grouped, &plan, route_sizes.max_items, begin, end);
        float grouped_b = timed(&grouped, &plan, route_sizes.max_items, begin, end);
        float control_b = timed(&direct, NULL, 0, begin, end);
        printf("{\"rows\":%u,\"control_ms\":[%.6f,%.6f],\"grouped_ms\":[%.6f,%.6f]}\n",
            rows, control_a, control_b, grouped_a, grouped_b);
        CUDA(cudaEventDestroy(begin));
        CUDA(cudaEventDestroy(end));
    }

    /* A rejected pick or upstream fault suppresses all grouped writes. */
    int32_t bad = -1;
    CUDA(cudaMemcpyAsync(direct.expert_ids.data, &bad, sizeof(bad), cudaMemcpyHostToDevice,
                         grouped.stream));
    check_guard(&grouped, &plan, route_sizes.max_items, LIE_Q4_EXPERT_ID);
    CUDA(cudaMemcpyAsync(direct.expert_ids.data, ids, sizeof(*ids), cudaMemcpyHostToDevice,
                         grouped.stream));
    grouped.upstream_status = allocate(sizeof(uint32_t));
    CUDA(cudaMemsetAsync(grouped.upstream_status.data, 1, sizeof(uint32_t), grouped.stream));
    check_guard(&grouped, &plan, route_sizes.max_items, LIE_Q4_EXPERT_UPSTREAM);
    printf("{\"rows\":%u,\"invalid_pick_suppressed\":true,\"upstream_fault_suppressed\":true}\n", rows);
    free(ids);
    const lie_cuda_span loans[] = {direct.x, direct.expert_ids, direct.status, direct.activations,
        direct.output, grouped.status, grouped.activations, grouped.output, grouped.upstream_status,
        plan.members, plan.items, plan.counts, plan.rank, plan.hist};
    for (size_t i = 0; i < sizeof(loans) / sizeof(*loans); ++i) if (loans[i].data) CUDA(cudaFree(loans[i].data));
}

static void check_decode_c1(const lie_cuda_qwen4exp_q4_experts_args *weights) {
    lie_cuda_qwen4exp_q4_experts_args direct = *weights;
    direct.rows = direct.output_f32 = 1;
    lie_cuda_qwen4exp_q4_experts_sizes sizes;
    REQUIRE(lie_cuda_qwen4exp_q4_experts_plan(&direct, &sizes, NULL) == LIE_OK);
    direct.x = allocate(sizes.input_bytes);
    direct.expert_ids = allocate(sizes.id_bytes);
    direct.activations = allocate(sizes.activation_bytes);
    direct.output = allocate(sizes.output_bytes);
    direct.status = allocate(sizes.status_bytes);
    fill_activations(direct.x);
    int32_t *ids = fill_ids(direct.expert_ids, 1);
    lie_cuda_qwen4exp_q4_experts_args candidate = direct;
    candidate.activations = allocate(sizes.activation_bytes);
    candidate.output = allocate(sizes.output_bytes);
    candidate.status = allocate(sizes.status_bytes);
    lie_error error = {0};
    check_status(lie_cuda_qwen4exp_q4_experts_enqueue(&direct, &error), &error);
    check_status(lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(&candidate, &error), &error);
    CUDA(cudaStreamSynchronize(direct.stream));
    uint32_t direct_status, candidate_status;
    CUDA(cudaMemcpy(&direct_status, direct.status.data, sizeof(direct_status), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&candidate_status, candidate.status.data, sizeof(candidate_status), cudaMemcpyDeviceToHost));
    REQUIRE(!direct_status && !candidate_status);
    const uint64_t activation_words = compare(direct.activations, candidate.activations, ids, WIDTH);
    float *expected = malloc(sizes.output_bytes), *actual = malloc(sizes.output_bytes);
    REQUIRE(expected && actual);
    CUDA(cudaMemcpy(expected, direct.output.data, sizes.output_bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(actual, candidate.output.data, sizes.output_bytes, cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(expected, actual, sizes.output_bytes) == 0);
    bool nonzero = false;
    for (size_t i = 0; i < sizes.output_bytes / sizeof(*actual); ++i) {
        REQUIRE(isfinite(actual[i]));
        if (ids[i / HIDDEN] == EXPERTS) REQUIRE(actual[i] == 0);
        nonzero |= actual[i] != 0;
    }
    REQUIRE(nonzero);
    printf("{\"decode_c1_activation_words\":%llu,\"decode_c1_f32_outputs\":%llu}\n",
           (unsigned long long)activation_words, (unsigned long long)(sizes.output_bytes / sizeof(float)));
    free(actual);
    free(expected);
    free(ids);
    const lie_cuda_span loans[] = {direct.x, direct.expert_ids, direct.status, direct.activations,
        direct.output, candidate.status, candidate.activations, candidate.output};
    for (size_t i = 0; i < sizeof(loans) / sizeof(*loans); ++i) CUDA(cudaFree(loans[i].data));
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--build-info")) {
        puts("{\"engine\":\"spark-q4-grouped-prefill\",\"synthetic\":true}");
        return 0;
    }
    const bool mma = argc == 2 && !strcmp(argv[1], "--mma-numerics");
    const bool decode_c1 = argc == 2 && !strcmp(argv[1], "--decode-c1");
    const bool tails = argc == 2 && !strcmp(argv[1], "--short-prefill");
    REQUIRE(argc == 1 || mma || decode_c1 || tails);
    if (mma) REQUIRE(setenv("LIE_DIAG_SPARK_Q4_DOWN_MMA", "1", 1) == 0);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    lie_cuda_qwen4exp_q4_experts_args weights = {.abi_version = LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI,
        .struct_bytes = sizeof(weights), .rows = 2048, .input_stride = HIDDEN + 8, .stream = stream,
        .swiglu_limit = 7.f, .gate = view(LIE_GGUF_Q4_K, HIDDEN, WIDTH),
        .up = view(LIE_GGUF_Q4_K, HIDDEN, WIDTH), .down = view(LIE_GGUF_MXFP4, WIDTH, HIDDEN)};
    lie_cuda_qwen4exp_q4_experts_sizes sizes;
    REQUIRE(lie_cuda_qwen4exp_q4_experts_plan(&weights, &sizes, NULL) == LIE_OK);
    weights.gate.encoded = allocate(sizes.gate_bytes);
    weights.up.encoded = allocate(sizes.up_bytes);
    weights.down.encoded = allocate(sizes.down_bytes);
    fill_weights(weights.gate.encoded, 1, 287, false);
    fill_weights(weights.up.encoded, 1, 739, false);
    fill_weights(weights.down.encoded, 0, 1337, mma);
    CUDA(cudaDeviceSynchronize());
    if (decode_c1) {
        check_decode_c1(&weights);
    } else if (tails) {
        const unsigned sizes_to_check[] = {512, 739, 803, 1023};
        for (size_t i = 0; i < sizeof(sizes_to_check) / sizeof(*sizes_to_check); ++i)
            run(&weights, sizes_to_check[i], false);
    } else {
        if (!mma) run(&weights, 13, false);
        run(&weights, 2048, mma);
    }
    CUDA(cudaFree(weights.down.encoded.data));
    CUDA(cudaFree(weights.up.encoded.data));
    CUDA(cudaFree(weights.gate.encoded.data));
    CUDA(cudaStreamDestroy(stream));
    return 0;
}
