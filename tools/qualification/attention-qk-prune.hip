// SPDX-License-Identifier: MIT
// Private shared-body specialization of MIT Gufo-f783fedb-derived attention.
// Only wholly masked QK tile math is skipped; original K/V reuse, softmax,
// PV, tile order, precision and block barriers remain the numerical owner.
#include "attention-qk-prune.h"
#define LIE_PRIVATE_ATTN_QK_TILE_PRUNE 1
#define WmmaCausalAttentionKernel WmmaQkPrunedAttentionKernel
#include "qwen_flash/attention_wmma.hpp"
#undef WmmaCausalAttentionKernel
#undef LIE_PRIVATE_ATTN_QK_TILE_PRUNE

#include "attention-qk-prune-entry.inc"
