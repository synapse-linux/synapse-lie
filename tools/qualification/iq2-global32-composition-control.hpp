// SPDX-License-Identifier: MIT
// Private host binding only. Compile the same canonical numerical translation
// unit in both arms; never change a device body or a production source recipe.
#ifndef LIE_IQ2_GLOBAL32_COMPOSITION_CONTROL_HPP
#define LIE_IQ2_GLOBAL32_COMPOSITION_CONTROL_HPP
#if !defined(LIE_IQ2_PRIVATE_MODEL_COMPOSITION_QUALIFICATION) || \
    !LIE_IQ2_PRIVATE_MODEL_COMPOSITION_QUALIFICATION
#error "IQ2 composition control requires explicit private qualification"
#endif
#if !defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) || \
    !LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED || \
    (defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
     LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC)
#error "IQ2 composition control requires the normal global32 entry"
#endif
#if !defined(LIE_IQ2_GLOBAL32_COMPOSITION_ARM) || \
    (LIE_IQ2_GLOBAL32_COMPOSITION_ARM != 0 && LIE_IQ2_GLOBAL32_COMPOSITION_ARM != 1)
#error "IQ2 composition arm must be exactly zero or one"
#endif
#include "lie/qwen_iq2_commit.h"

namespace lie::qualification {
inline bool iq2_global32_composition_default(bool normal_default,
                                            const char *environment_override) {
  // This fixture may replace only the normal (true, nullptr) call. The core
  // still makes the Boolean decision; no environment or phase gate is added.
  if (!normal_default || environment_override != nullptr) return false;
  return lie_qwen_iq2_commit_enabled(LIE_IQ2_GLOBAL32_COMPOSITION_ARM != 0,
                                    nullptr);
}
}  // namespace lie::qualification

// Included before the canonical TU, after the real C17 declaration above.
// Repeated public-header includes retain their own ordinary include guards.
#define lie_qwen_iq2_commit_enabled \
  ::lie::qualification::iq2_global32_composition_default
#endif
