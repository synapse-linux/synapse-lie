/* SPDX-License-Identifier: MIT */
#ifndef LIE_GDN_CONVENTION_H
#define LIE_GDN_CONVENTION_H
/* TensorFold checkpoints use grouped value heads and A_log. The pinned DS4
 * Qwen4Exp GGUF reader uses tiled value heads and already folded -exp(A_log).
 * This is a weight-format contract, not a performance/user option. */
typedef enum {
    LIE_GDN_TENSORFOLD = 0,
    LIE_GDN_GGUF_TILED = 1
} lie_gdn_convention;
#endif
