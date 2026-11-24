// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_Q2_CODE_MODEL_ENTRY_HPP
#define LIE_QWEN_Q2_CODE_MODEL_ENTRY_HPP
#include "lie/hip_qwen_q2_code_address.h"
#include "lie/hip_qwen_routed.h"

// Shared executor boundary for both clients. Ordinary phase admission belongs
// to C17; dimensions alone cannot admit decode, draft or batched requests.
// Both arms pay the same module residency query; actual loaded bytes must also
// be checked by the GPU model qualification. A failed submission never retries.
inline bool LieQ2CodeModelEnqueue(const lie_qwen_routed_request *request,
    const lie_qwen_routed_bindings *binding, uint32_t rows,
    bool ordinary_prefill, bool candidate, void *stream) {
    if (!lie_qwen_routed_code_global32_eligible(request, rows, ordinary_prefill))
        return lie_hip_qwen_routed(request, binding, stream);
    if (!lie_hip_qwen_q2_code_global32_resident())
        return false;
    return candidate ? lie_hip_qwen_routed_q2_code_global32(request, binding, stream)
                     : lie_hip_qwen_routed(request, binding, stream);
}
#endif
