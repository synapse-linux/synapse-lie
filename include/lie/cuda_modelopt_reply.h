/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_REPLY_H
#define LIE_CUDA_MODELOPT_REPLY_H
#include "lie/cuda_grammar_mask.h"
#include "lie/cuda_logprob_capture.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Optional prepared reply controls. Each pair is either fully present or
 * absent. The grammar and collector are request-specific; mask and capture
 * are reusable GPU owners on the model's existing queue. A serial request
 * retains these four owners until release/close. */
typedef struct {
    lie_grammar_constraint *grammar;
    lie_cuda_grammar_mask *mask;
    lie_probabilities *probabilities;
    lie_cuda_logprob_capture *capture;
} lie_cuda_modelopt_reply;
#ifdef __cplusplus
}
#endif
#endif
