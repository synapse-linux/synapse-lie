/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_KEPT_INTERNAL_H
#define LIE_CUDA_QWEN_SERIAL_KEPT_INTERNAL_H
#include "lie/cuda_qwen_serial_kept.h"
struct lie_cuda_qwen_serial_kept {
    lie_cuda_qwen_serial *owner;
    struct lie_cuda_qwen_serial_kept *next;
    lie_qcol_snapshot value;
    lie_cuda_qwen_serial_kept_sizes sizes;
    lie_cuda_qwen_serial_kept_phase phase;
    uint64_t generation;
    uint32_t use_mtp,borrowed,closing,pins;
};
/* Check teardown before dropping an owner's pins or latching cleanup; this
 * preserves live consumers' ability to progress after a normal refusal. */
lie_status lie_qser_kept_close_admit(lie_cuda_qwen_serial_kept *,uint32_t release_pins,lie_error *);
#endif
