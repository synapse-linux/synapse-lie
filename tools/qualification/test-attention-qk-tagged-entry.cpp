// SPDX-License-Identifier: MIT
// Instantiate the existing real-entry recorder for the distinct tagged symbol.
#define lie_diag_attention_qk_prune_submit lie_diag_attention_qk_tagged_submit
#define WmmaQkPrunedAttentionKernel WmmaQkTaggedAttentionKernel
#include "test-attention-qk-entry.cpp"
