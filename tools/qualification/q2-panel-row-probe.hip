// SPDX-License-Identifier: MIT
// Original ggml Rows4/dot/reduction body; encoded row coordinates only.
#include "q2-panel-row-probe.h"
#include "q2-panel-row-coordinates.h"
#include "../../kernels/hip/qwen_flash/moe_dot.hpp"
namespace lie::qwen_hip::moe_vector {
#include "q2-panel-row-dot-body.inc"
}
#define vec_dot_q2_K_q8_1 lie_q2_panel_row_dot
#define Q2DownRowsKernel Q2PanelRowCoordinatesDownRowsKernel
#include "q2-panel-row-vector.hpp"
#undef vec_dot_q2_K_q8_1
#define LIE_Q2_ENTRY lie_qualify_q2_panel_row_decode
#include "actual-q2-panel-native-entry.inc"
