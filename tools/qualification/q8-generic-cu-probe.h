/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_GENERIC_CU_PROBE_H
#define LIE_QUALIFY_Q8_GENERIC_CU_PROBE_H
#include "lie/qwen_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private, unadmitted original-Q8 singleton probe. Like the native entry,
 * pointers borrow already validated device spans; this API has no lengths.
 * Excludes prefill, MTP, cooperative, HC, ahead and planar-vocabulary paths. */
int lie_qualify_q8_generic_cu(const void *weights, const void *input,
    float *output, const lie_qwen_dense_request *, bool ordinary_decode,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
