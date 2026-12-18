// SPDX-License-Identifier: MIT AND Apache-2.0
// Numerical schedule from LIE 7382bac210, kernels/cuda/q8_shared_pair.cu.
// Reuse its original Q8_0 reconstruction and TensorFold SwiGLU. The C owner
// lends the forward buffers directly. Retain third_party/TensorFold-LICENSE
// and third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
#include "cuda_q8_shared_pair.h"
#include "experts.cuh"
#include "iq2_pair_rne.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>

namespace {
constexpr unsigned rows = LIE_Q8_SHARED_PAIR_M;
constexpr unsigned width = LIE_Q8_SHARED_PAIR_N;
constexpr unsigned inner = LIE_Q8_SHARED_PAIR_K;
constexpr unsigned joined_width = 2u * width;
constexpr unsigned threads = 256u;

__global__ void prepare_shared_pair(const unsigned char *gate,
    const unsigned char *up, uint32_t *operands) {
    constexpr unsigned words = width * inner;
    constexpr unsigned row_bytes = inner / 32u * 34u;
    for (unsigned word = blockIdx.x * blockDim.x + threadIdx.x; word < words;
         word += gridDim.x * blockDim.x) {
        const unsigned row = word / (inner / 2u);
        const unsigned k = word % (inner / 2u) * 2u;
        const auto *source = row < width ? gate : up;
        const auto *block = source + (row % width) * row_bytes + k / 32u * 34u;
        const auto *codes = reinterpret_cast<const signed char *>(block + 2u);
        const float scale = __half2float(*reinterpret_cast<const __half *>(block));
        const float low = __fmul_rn(scale, static_cast<float>(codes[k % 32u]));
        const float high = __fmul_rn(scale, static_cast<float>(codes[k % 32u + 1u]));
        operands[word] = lie_iq2_pair_rne::pack(low, high);
    }
}

__global__ void shared_pair_swiglu(const float *logits, __nv_bfloat16 *activation,
    float limit, const uint32_t *guard) {
    if (guard && *guard) return;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned at = i / width * joined_width + i % width;
    activation[i] = __float2bfloat16_rn(swiglu(logits[at], logits[at + width], limit));
}

lie_status fail(lie_status status, lie_error *e, const char *why) {
    if (e) std::snprintf(e->message, sizeof(e->message), "Shared Q8 pair: %s", why);
    return status;
}

lie_status blas_result(cublasStatus_t status, lie_error *e, const char *where) {
    if (status == CUBLAS_STATUS_SUCCESS) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "Shared Q8 pair %s: %d",
        where, static_cast<int>(status));
    return LIE_BACKEND_FAILED;
}

lie_status launch_result(lie_error *e) {
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? LIE_OK : fail(LIE_BACKEND_FAILED, e, cudaGetErrorString(status));
}

struct Loan {
    lie_cuda_span span;
    uint64_t accessed;
    uintptr_t alignment;
};

template <size_t count>
bool valid_loans(const Loan (&loans)[count]) {
    for (size_t i = 0; i < count; ++i) {
        const auto &loan = loans[i];
        if (!loan.accessed) continue;
        const uintptr_t begin = reinterpret_cast<uintptr_t>(loan.span.data);
        if (!begin || begin % loan.alignment || loan.span.bytes < loan.accessed ||
            loan.span.bytes > UINTPTR_MAX - begin) return false;
        for (size_t j = 0; j < i; ++j) {
            if (!loans[j].accessed) continue;
            const uintptr_t prior = reinterpret_cast<uintptr_t>(loans[j].span.data);
            if (begin < prior + loans[j].accessed && prior < begin + loan.accessed) return false;
        }
    }
    return true;
}
}

extern "C" lie_status lie_cuda_q8_shared_pair_handle_create(void **out, lie_error *e) {
    if (!out || *out) return fail(LIE_INVALID, e, "invalid handle output");
    cublasHandle_t handle = nullptr;
    lie_status status = blas_result(cublasCreate(&handle), e, "create");
    *out = handle;
    if (status == LIE_OK)
        status = blas_result(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST), e, "host scalars");
    if (status == LIE_OK)
        status = blas_result(cublasSetMathMode(handle, static_cast<cublasMath_t>(
            CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)), e, "F32 reduction");
    if (status == LIE_OK)
        status = blas_result(cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED), e, "no atomics");
    return status;
}

extern "C" lie_status lie_cuda_q8_shared_pair_handle_close(void **out, lie_error *e) {
    if (!out) return fail(LIE_INVALID, e, "missing handle owner");
    if (!*out) return LIE_OK;
    auto handle = static_cast<cublasHandle_t>(*out);
    lie_status status = blas_result(cublasSetWorkspace(handle, nullptr, 0), e, "release workspace");
    if (status == LIE_OK) status = blas_result(cublasDestroy(handle), e, "destroy");
    if (status == LIE_OK) *out = nullptr;
    return status;
}

extern "C" lie_status lie_cuda_q8_shared_pair_prepare(lie_cuda_span gate, lie_cuda_span up,
    lie_cuda_span operands, void *stream, lie_error *e) {
    const Loan loans[] = {{gate, LIE_Q8_SHARED_PAIR_RAW_BYTES, 2u},
        {up, LIE_Q8_SHARED_PAIR_RAW_BYTES, 2u}, {operands, LIE_Q8_SHARED_PAIR_OPERAND_BYTES, 128u}};
    if (!stream || gate.bytes != LIE_Q8_SHARED_PAIR_RAW_BYTES ||
        up.bytes != LIE_Q8_SHARED_PAIR_RAW_BYTES || !valid_loans(loans))
        return fail(LIE_INVALID, e, "invalid original weight loans");
    prepare_shared_pair<<<4096u, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned char *>(gate.data), static_cast<const unsigned char *>(up.data),
        static_cast<uint32_t *>(operands.data));
    return launch_result(e);
}

extern "C" lie_status lie_cuda_q8_shared_pair_enqueue(const lie_cuda_q8_shared_pair_args *a, lie_error *e) {
    if (!a || !a->handle || !a->stream || !std::isfinite(a->swiglu_limit) || a->swiglu_limit < 0.f)
        return fail(LIE_INVALID, e, "invalid forward descriptor");
    const Loan loans[] = {{a->operands, LIE_Q8_SHARED_PAIR_OPERAND_BYTES, 128u},
        {a->input, LIE_Q8_SHARED_PAIR_INPUT_BYTES, 16u}, {a->logits, LIE_Q8_SHARED_PAIR_LOGIT_BYTES, 128u},
        {a->activation, LIE_Q8_SHARED_PAIR_OUTPUT_BYTES, 16u},
        {a->workspace, LIE_Q8_SHARED_PAIR_WORKSPACE_BYTES, 256u},
        {a->guard, a->guard.data || a->guard.bytes ? sizeof(uint32_t) : 0u, alignof(uint32_t)}};
    if (!valid_loans(loans)) return fail(LIE_INVALID, e, "invalid or overlapping forward loans");

    auto handle = static_cast<cublasHandle_t>(a->handle);
    auto stream = static_cast<cudaStream_t>(a->stream);
    lie_status status = blas_result(cublasSetStream(handle, stream), e, "set stream");
    // Setting the stream resets the cuBLAS workspace.
    if (status == LIE_OK)
        status = blas_result(cublasSetWorkspace(handle, a->workspace.data,
            LIE_Q8_SHARED_PAIR_WORKSPACE_BYTES), e, "set workspace");
    if (status != LIE_OK) return status;
    const float one = 1.f, zero = 0.f;
    status = blas_result(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, joined_width, rows, inner, &one,
        a->operands.data, CUDA_R_16BF, inner, a->input.data, CUDA_R_16BF, inner,
        &zero, a->logits.data, CUDA_R_32F, joined_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), e,
        "F32 gate/up GEMM");
    if (status != LIE_OK) return status;
    static_assert(rows * width % threads == 0u, "exact shared activation grid");
    shared_pair_swiglu<<<rows * width / threads, threads, 0, stream>>>(
        static_cast<const float *>(a->logits.data), static_cast<__nv_bfloat16 *>(a->activation.data),
        a->swiglu_limit, static_cast<const uint32_t *>(a->guard.data));
    return launch_result(e);
}
