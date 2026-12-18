// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors, Synapse adaptations.
// Shared by explicit restoration and the first load after pair acceptance.
// The last lane element preserves the original arithmetic contraction.
const float key = update[(h % k_heads) * d + k];
const float decay = update[k_heads * d + h];
const float beta = update[k_heads * d + v_heads + h];
const float error = update[k_heads * d + 2 * v_heads + h * d + j];
const float correction = __fmul_rn(error, key);
value = (k + 1) % (d / kGdnLanes) == 0
            ? GdnLastUpdate(value, decay, error, key, beta)
            : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
