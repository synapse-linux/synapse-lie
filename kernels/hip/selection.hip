// SPDX-License-Identifier: MIT
#include "lie/hip_gpu_selection.h"
#include "selection.hpp"
namespace {
using namespace lie::gpu_selection_hip;
}
extern "C" bool lie_hip_argmax(const float *logits, lie_gpu_argmax_candidate *scratch, int32_t *out,
                               uint32_t rows, uint32_t vocab, void *opaque) {
    lie_gpu_argmax_plan p;
    if (!logits || !scratch || !out || !lie_gpu_argmax_plan_make(rows, vocab, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(p.partial.x, p.partial.y), dim3(p.partial.threads),
                       0, stream, logits, scratch, vocab);
    hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(p.finish.x), dim3(p.finish.threads), 0, stream,
                       logits, scratch, out, vocab);
    return true;
}
extern "C" bool lie_hip_penalized_argmax(const float *logits,
    lie_gpu_greedy_penalty_rows penalties, float repeat, float frequency, float presence,
    lie_gpu_penalty_argmax_candidate *scratch, lie_gpu_argmax_candidate *out,
    uint32_t rows, uint32_t vocab, void *opaque) {
    lie_gpu_argmax_plan p;
    if (!logits || !scratch || !out ||
        !lie_gpu_penalty_argmax_plan_make(rows, vocab, &p) || penalties.offsets[0] != 0 ||
        !__builtin_isfinite(repeat) || repeat <= 0 ||
        !__builtin_isfinite(frequency) || !__builtin_isfinite(presence))
        return false;
    for (uint32_t i = 0; i < rows; ++i)
        if (penalties.offsets[i] > penalties.offsets[i + 1])
            return false;
    if (penalties.offsets[rows] && !penalties.penalties)
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(PenaltyArgmaxPartialKernel, dim3(p.partial.x, p.partial.y),
                       dim3(p.partial.threads), 0, stream, logits, penalties,
                       repeat, frequency, presence, scratch, vocab);
    hipLaunchKernelGGL(PenaltyArgmaxFinishKernel, dim3(p.finish.x),
                       dim3(p.finish.threads), 0, stream, logits, scratch, out, vocab);
    return true;
}
extern "C" bool lie_hip_gather_candidates(const float *logits, const uint32_t *ids,
                                          lie_gpu_argmax_candidate *out, uint32_t rows,
                                          uint32_t vocab, void *opaque) {
    lie_gpu_launch_grid p;
    if (!logits || !ids || !out || !lie_gpu_gather_candidates_plan(rows, vocab, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(p.x), dim3(p.threads), 0, stream, logits,
                       ids, out, rows, vocab);
    return true;
}
extern "C" bool lie_hip_topk_candidates(const float *logits, uint32_t *ids, uint32_t *scratch,
                                        float *scores, uint32_t vocab, void *opaque) {
    lie_gpu_topk_plan p;
    if (!logits || !ids || !scratch || !scores || !lie_gpu_topk_plan_make(vocab, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    uint32_t *buffers[2] = {ids, scratch};
    for (uint32_t i = 0; i < p.count; ++i) {
        const auto &step = p.steps[i];
        const uint32_t *source = step.source < 0 ? nullptr : buffers[step.source];
        hipLaunchKernelGGL((MtpCandidateTileKernel<LIE_GPU_TOPK_KEEP>), dim3(step.grid.x),
                           dim3(step.grid.threads), 0, stream, logits, source,
                           buffers[step.destination], step.scores ? scores : nullptr, step.size,
                           vocab);
    }
    return true;
}
