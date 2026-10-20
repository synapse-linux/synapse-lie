/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_HC_PAIR_H
#define LIE_HIP_QWEN_HC_PAIR_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Fixed HC10240/rank320/hidden2560/streams4, two through eight rows. Borrowed,
 * nonoverlapping device spans on an ordered stream. Weights F16, all other
 * tensors F32; no allocation, narrowing, synchronization or last-error query.
 * False refuses the binding before enqueue. Caller checks HIP completion.
 * down output: rows*320; up low: rows*320, xn: rows*10240,
 * mixed: rows*2560, optional gates: rows*10240. Injection weights:4*10240,
 * output:rows*4*10, written only when injection weights are supplied. */
bool lie_hip_qwen_hc_pair_down(const void *weights,const float *input,
    float *output,uint32_t rows,void *stream);
bool lie_hip_qwen_hc_pair_up_mix(const void *weights,const float *low,
    const float *xn,const float *inject_weights,float *mixed,float *inject,
    float *gate_witness,uint32_t rows,void *stream);
#ifdef __cplusplus
}
#endif
#endif
