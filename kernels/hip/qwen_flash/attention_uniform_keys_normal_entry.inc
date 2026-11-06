// SPDX-License-Identifier: MIT
// Preserve the current borrowed enqueue and its ten-argument launch ABI.
#define lie_diag_attention_qk_prune_submit lie_diag_attention_qk_tagged_submit
#define WmmaQkPrunedAttentionKernel WmmaTaggedUniformKeysKernel
#include "attention-qk-prune-entry.inc"
#undef WmmaQkPrunedAttentionKernel
#undef lie_diag_attention_qk_prune_submit
