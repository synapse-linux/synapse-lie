/* SPDX-License-Identifier: MIT */
/* Screen Kyojin's per-shape rocBLAS solution idea on LIE's original-Q8
 * reconstruction GEMM geometry. No model is loaded or converted here. */
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {
void require(bool okay, const char *what) {
    if (!okay) { std::fprintf(stderr, "%s\n", what); std::exit(2); }
}
void hip(hipError_t result, const char *what) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(result));
        std::exit(2);
    }
}
void roc(rocblas_status result, const char *what) {
    if (result != rocblas_status_success) {
        std::fprintf(stderr, "%s: rocBLAS status %d\n", what, int(result));
        std::exit(2);
    }
}
__global__ void fill(__half *data, size_t count, uint32_t seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = __float2half_rn(float(int((i * 13 + seed) % 127) - 63) * 0.003f);
}
struct Shape { int k, rows, tokens, pitch; };
struct Sample { int solution; float ms; };

template <class F> float time_call(F &&call, hipStream_t stream, int repeats) {
    if (!call()) return -1.0f;
    hipEvent_t begin = nullptr, end = nullptr;
    hip(hipEventCreate(&begin), "create start event");
    hip(hipEventCreate(&end), "create end event");
    hip(hipEventRecord(begin, stream), "record start");
    for (int i = 0; i < repeats; ++i) {
        if (!call()) {
            hip(hipEventDestroy(begin), "destroy start event");
            hip(hipEventDestroy(end), "destroy end event");
            return -1.0f;
        }
    }
    hip(hipEventRecord(end, stream), "record end");
    hip(hipEventSynchronize(end), "finish timing");
    float milliseconds = 0;
    hip(hipEventElapsedTime(&milliseconds, begin, end), "read timing");
    hip(hipEventDestroy(begin), "destroy start event");
    hip(hipEventDestroy(end), "destroy end event");
    return milliseconds / repeats;
}
}

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
        std::puts("{\"event\":\"identity\",\"schema\":\"synapse-lie.glm53-q8-rocblas-scan.v1\",\"gpu_required\":false,\"shapes\":[\"k4096-m8192\",\"k8192-m4096\"],\"tokens\":2048,\"output\":\"f16\",\"input_pitch_extra\":64}");
        return 0;
    }
    require(argc == 3 && std::strcmp(argv[1], "--shape") == 0,
            "Usage: glm53-q8-rocblas-scan --shape k4096-m8192|k8192-m4096");
    Shape shape{};
    if (std::strcmp(argv[2], "k4096-m8192") == 0) shape = {4096, 8192, 2048, 4160};
    else if (std::strcmp(argv[2], "k8192-m4096") == 0) shape = {8192, 4096, 2048, 8256};
    else require(false, "unsupported shape");

    const size_t weight_count = size_t(shape.k) * shape.rows;
    const size_t input_count = size_t(shape.pitch) * shape.tokens;
    const size_t output_count = size_t(shape.rows) * shape.tokens;
    __half *weights = nullptr, *input = nullptr, *output = nullptr, *reference = nullptr;
    hip(hipMalloc(&weights, weight_count * sizeof(__half)), "allocate F16 weights");
    hip(hipMalloc(&input, input_count * sizeof(__half)), "allocate pitched F16 input");
    hip(hipMalloc(&output, output_count * sizeof(__half)), "allocate F16 output");
    hip(hipMalloc(&reference, output_count * sizeof(__half)), "allocate F16 reference");
    hipStream_t stream = nullptr;
    hip(hipStreamCreate(&stream), "create stream");
    fill<<<(weight_count + 255) / 256, 256, 0, stream>>>(weights, weight_count, 17);
    fill<<<(input_count + 255) / 256, 256, 0, stream>>>(input, input_count, 23);
    hip(hipGetLastError(), "initialize operands");
    hip(hipStreamSynchronize(stream), "finish operand initialization");

    hipblasHandle_t hipblas = nullptr;
    require(hipblasCreate(&hipblas) == HIPBLAS_STATUS_SUCCESS, "create HIPBLAS handle");
    require(hipblasSetStream(hipblas, stream) == HIPBLAS_STATUS_SUCCESS, "set HIPBLAS stream");
    rocblas_handle rocblas = nullptr;
    roc(rocblas_create_handle(&rocblas), "create rocBLAS handle");
    roc(rocblas_set_stream(rocblas, stream), "set rocBLAS stream");
    roc(rocblas_set_pointer_mode(rocblas, rocblas_pointer_mode_host), "set host scalars");
    roc(rocblas_set_atomics_mode(rocblas, rocblas_atomics_not_allowed), "disable BLAS atomics");

    const float alpha = 1.0f, beta = 0.0f;
    const auto baseline = [&]() {
        return hipblasGemmEx(hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                            shape.rows, shape.tokens, shape.k,
                            &alpha, weights, HIP_R_16F, shape.k,
                            input, HIP_R_16F, shape.pitch,
                            &beta, output, HIP_R_16F, shape.rows,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)
               == HIPBLAS_STATUS_SUCCESS;
    };
    const auto solution = [&](int index, __half *destination) {
        return rocblas_gemm_ex(rocblas, rocblas_operation_transpose,
                               rocblas_operation_none, shape.rows, shape.tokens,
                               shape.k, &alpha, weights, rocblas_datatype_f16_r,
                               shape.k, input, rocblas_datatype_f16_r, shape.pitch,
                               &beta, destination, rocblas_datatype_f16_r,
                               shape.rows, destination, rocblas_datatype_f16_r,
                               shape.rows, rocblas_datatype_f32_r,
                               rocblas_gemm_algo_solution_index, index,
                               rocblas_gemm_flags_none) == rocblas_status_success;
    };

    char version[256]{};
    roc(rocblas_get_version_string(version, sizeof(version)), "read rocBLAS version");
    hipDeviceProp_t device{};
    hip(hipGetDeviceProperties(&device, 0), "read device properties");
    rocblas_int count = 0;
    roc(rocblas_gemm_ex_get_solutions(rocblas, rocblas_operation_transpose,
        rocblas_operation_none, shape.rows, shape.tokens, shape.k,
        &alpha, weights, rocblas_datatype_f16_r, shape.k,
        input, rocblas_datatype_f16_r, shape.pitch,
        &beta, output, rocblas_datatype_f16_r, shape.rows,
        output, rocblas_datatype_f16_r, shape.rows,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        rocblas_gemm_flags_none, nullptr, &count), "count rocBLAS solutions");
    require(count >= 0 && count <= 4096, "solution count exceeds bounded scan");
    std::vector<rocblas_int> indices(count);
    if (count) roc(rocblas_gemm_ex_get_solutions(rocblas,
        rocblas_operation_transpose, rocblas_operation_none,
        shape.rows, shape.tokens, shape.k, &alpha, weights,
        rocblas_datatype_f16_r, shape.k, input, rocblas_datatype_f16_r,
        shape.pitch, &beta, output, rocblas_datatype_f16_r,
        shape.rows, output, rocblas_datatype_f16_r, shape.rows,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        rocblas_gemm_flags_none, indices.data(), &count), "list rocBLAS solutions");
    std::printf("{\"event\":\"shape\",\"shape\":\"%s\",\"k\":%d,\"rows\":%d,\"tokens\":%d,\"pitch\":%d,\"solutions\":%d,\"rocblas_version\":\"%s\",\"arch\":\"%s\"}\n",
                argv[2], shape.k, shape.rows, shape.tokens, shape.pitch,
                int(count), version, device.gcnArchName);
    std::fflush(stdout);
    float default_best = std::numeric_limits<float>::infinity();
    for (int round = 0; round < 3; ++round) {
        const float ms = time_call(baseline, stream, 5);
        require(ms > 0, "default HIPBLAS GEMM failed");
        default_best = std::min(default_best, ms);
        std::printf("{\"event\":\"default\",\"round\":%d,\"ms\":%.9g}\n", round, ms);
    }
    std::vector<Sample> screened;
    screened.reserve(count);
    for (int i = 0; i < count; ++i) {
        const float ms = time_call([&]() { return solution(indices[i], output); }, stream, 1);
        std::printf("{\"event\":\"solution\",\"index\":%d,\"ms\":%.9g,\"valid\":%s}\n",
                    int(indices[i]), ms, ms > 0 ? "true" : "false");
        if (ms > 0) screened.push_back({int(indices[i]), ms});
        if ((i & 31) == 31) std::fflush(stdout);
    }
    std::sort(screened.begin(), screened.end(), [](const Sample &a, const Sample &b) {
        return a.ms == b.ms ? a.solution < b.solution : a.ms < b.ms;
    });
    const size_t finalists = std::min(size_t(4), screened.size());
    std::vector<float> finalist_best(finalists, std::numeric_limits<float>::infinity());
    for (int round = 0; round < 3; ++round) {
        const float ms = time_call(baseline, stream, 5);
        require(ms > 0, "default HIPBLAS retime failed");
        default_best = std::min(default_best, ms);
        std::printf("{\"event\":\"default\",\"round\":%d,\"ms\":%.9g}\n", round + 3, ms);
        for (size_t i = 0; i < finalists; ++i) {
            const float trial = time_call([&]() { return solution(screened[i].solution, output); },
                                          stream, 5);
            if (trial > 0) finalist_best[i] = std::min(finalist_best[i], trial);
            std::printf("{\"event\":\"finalist\",\"round\":%d,\"index\":%d,\"ms\":%.9g}\n",
                        round, screened[i].solution, trial);
        }
    }
    // rocBLAS solution indices are signed: negative values are valid too.
    int winner = 0;
    bool winner_is_default = true;
    float winner_ms = default_best;
    for (size_t i = 0; i < finalists; ++i)
        if (finalist_best[i] < winner_ms) {
            winner = screened[i].solution;
            winner_is_default = false;
            winner_ms = finalist_best[i];
        }
    size_t changed = 0;
    if (!winner_is_default) {
        require(baseline(), "default HIPBLAS reference failed");
        hip(hipMemcpyAsync(reference, output, output_count * sizeof(__half),
                           hipMemcpyDeviceToDevice, stream), "capture default result");
        require(solution(winner, output), "selected rocBLAS solution failed");
        std::vector<uint16_t> original(output_count), selected(output_count);
        hip(hipStreamSynchronize(stream), "finish output comparison");
        hip(hipMemcpy(original.data(), reference, original.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost), "copy default result");
        hip(hipMemcpy(selected.data(), output, selected.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost), "copy selected result");
        for (size_t i = 0; i < output_count; ++i) changed += original[i] != selected[i];
    }
    std::printf("{\"event\":\"complete\",\"shape\":\"%s\",\"solutions\":%d,\"valid_solutions\":%zu,\"default_ms\":%.9g,\"winner\":%d,\"winner_is_default\":%s,\"winner_ms\":%.9g,\"gemm_gain_percent\":%.9g,\"output_comparison_performed\":%s,\"output_bits_different\":%zu,\"output_values\":%zu,\"quality_gate_used\":false}\n",
                argv[2], int(count), screened.size(), default_best, winner,
                winner_is_default ? "true" : "false",
                winner_ms, (1.0f - winner_ms / default_best) * 100.0f,
                winner_is_default ? "false" : "true", changed, output_count);
    std::fflush(stdout);
    roc(rocblas_destroy_handle(rocblas), "destroy rocBLAS handle");
    require(hipblasDestroy(hipblas) == HIPBLAS_STATUS_SUCCESS, "destroy HIPBLAS handle");
    hip(hipStreamDestroy(stream), "destroy stream");
    hip(hipFree(reference), "release F16 reference");
    hip(hipFree(output), "release F16 output");
    hip(hipFree(input), "release F16 input");
    hip(hipFree(weights), "release F16 weights");
    return 0;
}
