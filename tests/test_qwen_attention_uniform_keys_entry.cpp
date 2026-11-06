// SPDX-License-Identifier: MIT
// Record the actual normal entry include, reusing the existing typed oracle.
// No device body, GPU numerical value or performance claim is involved.
#define LIE_TEST_ATTN_ENTRY_FUNCTION lie_diag_attention_qk_tagged_submit
#define LIE_TEST_ATTN_ENTRY_KERNEL WmmaTaggedUniformKeysKernel
#define LIE_TEST_ATTN_ENTRY_INCLUDE "qwen_flash/attention_uniform_keys_normal_entry.inc"
#include "../tools/qualification/test-attention-qk-entry.cpp"
