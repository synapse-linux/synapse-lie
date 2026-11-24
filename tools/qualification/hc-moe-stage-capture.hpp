// SPDX-License-Identifier: MIT
#include "kernel-stage-capture.hpp"
struct HcMoeStageProtocol {
 static constexpr const char* schema="lie.hc-moe-stage-samples.v1";
 static constexpr unsigned marks=LIE_HMS_MARKS;
 static constexpr std::size_t capacity_words=LIE_HMS_WORDS;
 // Short intervals may be below one wall-clock tick; retain them as unresolved.
 static constexpr bool strict_order=false;
 static std::size_t active_words(unsigned rows){return std::size_t(rows)*LIE_HMS_WAVES*LIE_HMS_MARKS;}
};
using HcMoeStageCapture=KernelStageCapture<HcMoeStageProtocol>;
