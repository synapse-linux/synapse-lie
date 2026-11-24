// SPDX-License-Identifier: MIT
// Gufo contributors; Synapse adaptations, see third_party/gufo-NOTICE.
// Private specialization; the normal source and its object stay unchanged.
#include "attention-chunk2048.h"
#include "attention-qk-tagged.h"
#define LIE_PRIVATE_ATTN_QK_TAGGED 1
#include "attention-chunk2048-body.hpp"
#undef LIE_PRIVATE_ATTN_QK_TAGGED
#include "attention-chunk2048-entry.inc"
