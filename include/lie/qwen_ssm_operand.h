/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SSM_OPERAND_H
#define LIE_QWEN_SSM_OPERAND_H
#include "lie/qwen_q8_planar.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable prefill operand, reconstructed with the current Q8 -> F16
 * arithmetic. The original Q8 tensor remains owned and used by AR. This
 * descriptor allocates nothing; the budget is additional resident bytes. */
typedef struct {
    uint32_t abi_version, m, k, blocks, pack_grid;
    size_t source_bytes, operand_bytes;
} lie_qwen_ssm_operand_plan;
bool lie_qwen_ssm_operand_plan_make(size_t m, size_t k, size_t budget,
    lie_qwen_ssm_operand_plan *out);
bool lie_qwen_ssm_operand_plan_valid(const lie_qwen_ssm_operand_plan *);
/* Borrowed, nonoverlapping device spans. Successful validation is neither
 * device accessibility nor completion. The caller retains all lifetimes. */
typedef struct {
    const void *operand, *input;
    const float *conv_weights, *history;
    float *qkv, *convolved;
    size_t operand_bytes, input_bytes, conv_bytes, history_bytes;
    size_t qkv_bytes, convolved_bytes;
    uint32_t rows;
} lie_qwen_ssm_operand_io;
bool lie_qwen_ssm_operand_pack_valid(const void *source, size_t source_bytes,
    void *operand, size_t operand_bytes, const lie_qwen_ssm_operand_plan *);
bool lie_qwen_ssm_operand_io_valid(const lie_qwen_ssm_operand_io *,
    const lie_qwen_ssm_operand_plan *);
/* Same original Q8_0 code/scale bits in the existing planar mirror. This
 * prefill-only diagnostic supports the reached SSM16384x2560 shape; no
 * allocation, format conversion, ownership or automatic runtime selection. */
bool lie_qwen_ssm_planar_io_valid(const lie_qwen_ssm_operand_io *,
    const lie_qwen_q8_planar_plan *);
/* Lossless Q8_0 panel: eight original scales (16 bytes), then eight
 * 32-byte code payloads. Each 272-byte panel is 16-byte aligned; total bytes
 * equal the source. The original tensor and mirror coexist in the budget.
 * Experimental descriptor: no automatic model route or ownership. */
typedef struct {
    uint32_t abi_version,m,k,blocks,pack_grid,panel_blocks,panel_bytes;
    size_t source_bytes,mirror_bytes;
} lie_qwen_ssm_panel_plan;
bool lie_qwen_ssm_panel_plan_make(size_t m,size_t k,size_t budget,
    lie_qwen_ssm_panel_plan *out);
bool lie_qwen_ssm_panel_plan_valid(const lie_qwen_ssm_panel_plan *);
bool lie_qwen_ssm_panel_pack_valid(const void *source,size_t source_bytes,
    void *mirror,size_t mirror_bytes,const lie_qwen_ssm_panel_plan *);
bool lie_qwen_ssm_panel_io_valid(const lie_qwen_ssm_operand_io *,
    const lie_qwen_ssm_panel_plan *);
#ifdef __cplusplus
}
#endif
#endif
