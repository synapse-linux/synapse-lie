// SPDX-License-Identifier: MIT
// Private lossless compact-mask metadata over the shared Gufo-derived body.
#include "attention-qk-tagged.h"
#define LIE_PRIVATE_ATTN_QK_TAGGED 1
#define WmmaCausalAttentionKernel WmmaQkTaggedAttentionKernel
#include "qwen_flash/attention_wmma.hpp"
#undef WmmaCausalAttentionKernel
#undef LIE_PRIVATE_ATTN_QK_TAGGED
// Reuse the identical borrowed enqueue and its shared C17 geometry owner.
#define lie_diag_attention_qk_prune_submit lie_diag_attention_qk_tagged_submit
#define WmmaQkPrunedAttentionKernel WmmaQkTaggedAttentionKernel
#include "attention-qk-prune-entry.inc"
#undef WmmaQkPrunedAttentionKernel
#undef lie_diag_attention_qk_prune_submit
