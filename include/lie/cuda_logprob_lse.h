/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_LSE_H
#define LIE_CUDA_LOGPROB_LSE_H
#include "lie/cuda_memory.h"
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LOGPROB_LSE_ABI 1u
#define LIE_CUDA_LOGPROB_LSE_SOURCE_SHA256 "bc1681e7c53a6a322cb3b12ff0c3a208b17456662d84a822279de49e84ee3d42"
typedef struct lie_cuda_logprob_lse lie_cuda_logprob_lse;
typedef struct {
    const unsigned char *data;
    size_t bytes;
    char symbol[128];
    uint32_t warps,ctas,shared_bytes,arguments;
} lie_cuda_logprob_lse_image;
typedef struct {
    uint32_t abi_version,struct_bytes,columns,stride,sm;
    char source_sha256[65];
    lie_cuda_logprob_lse_image parts,finish;
} lie_cuda_logprob_lse_bundle;
typedef struct {
    uint32_t rows,columns,stride,tiles,finish_block,original_width;
    uint64_t input_bytes,parts_bytes,lse_bytes;
} lie_cuda_logprob_lse_sizes;
typedef struct {
    uint64_t metadata_bytes,binary_bytes,submissions;
    uint32_t columns,stride,sm,failed;
} lie_cuda_logprob_lse_status;
/* Immutable, qualified build artifact from the UNCHANGED original
 * TensorFold17c73e18 cuda/logprobs.py _parts/_finish. Production runtime is C17
 * + CUDA Driver API; no Python/Triton/ATen runtime or alternate reduction.
 * Four warps, one CTA, original1024 tiles and finish next_power_of_two tree.
 * Additional compiler scratch arguments are NULL only when the builder proved
 * their required sizes zero. Bundle/source identity is an admission contract,
 * not proof of device numerical equality or artifact qualification. */
lie_status lie_cuda_logprob_lse_plan(const lie_cuda_logprob_lse_bundle *,uint32_t rows,lie_cuda_logprob_lse_sizes *,lie_error *);
size_t lie_cuda_logprob_lse_storage(void);
/* Startup-only module loading on one pinned allocator queue. Binary/symbol
 * descriptor remains immutable through close. Driver code/context resources
 * are not allocator buffer loans; native fit and initial free-room capture
 * must include module loading. Partial failure returns a poisoned closable
 * owner. No queue/event/worker is created. */
lie_status lie_cuda_logprob_lse_create(lie_cuda_memory *,const lie_cuda_logprob_lse_bundle *,uint64_t metadata_budget,lie_cuda_logprob_lse **,lie_error *);
/* Two original kernels, parts THEN finish, on the existing queue. Input BF16,
 * private F32 parts/lse;16-byte alignment matches the built pointer
 * specialization. Caller retains all spans through checked queue retirement.
 * No payload read, HOST wait, allocation, JIT, query, completion or state/output
 * publication. Source must already have passed its producer's fault frontier. */
lie_status lie_cuda_logprob_lse_enqueue(lie_cuda_logprob_lse *,uint32_t rows,lie_cuda_span input,lie_cuda_span parts,lie_cuda_span lse,lie_error *);
lie_status lie_cuda_logprob_lse_snapshot(lie_cuda_logprob_lse *,lie_cuda_logprob_lse_status *,lie_error *);
/* Creator/current-device only. Drain THIS pinned queue before unload/unpin.
 * Close may block at shutdown; any drain/unload/unpin failure retains ownership
 * for checked retry. Enclosing inference stops before initiating close. */
lie_status lie_cuda_logprob_lse_close(lie_cuda_logprob_lse **,lie_error *);
/* Emitted by the build-only original-kernel bundle generator when configured.
 * No default artifact or approximate numerical fallback is supplied. */
const lie_cuda_logprob_lse_bundle *lie_cuda_logprob_lse_generated(void);
#ifdef __cplusplus
}
#endif
#endif
