/* SPDX-License-Identifier: MIT */
#include "hc-up-subwave-binding.h"

/* This existing HIP bridge is numerical-only. The span policy stays C17. */
extern bool lie_qualify_hcu_subwave(unsigned, const void *, const float *,
    const float *, const float *, float *, float *, float *, void *);

size_t lie_hcu_required_bytes(unsigned role) {
    static const size_t required[LIE_HCU_ROLE_COUNT] = {
        10240U * 320U * 2U, 320U * 4U, 4U * 2560U * 4U,
        4U * 4U * 2560U * 4U, 2560U * 4U, 4U * 10U * 4U,
        4U * 2560U * 4U
    };
    return role < LIE_HCU_ROLE_COUNT ? required[role] : 0;
}

static bool enabled(const lie_hcu_binding *b, unsigned role) {
    return role == LIE_HCU_GATES ? b->witness :
        (role == LIE_HCU_INJECT || role == LIE_HCU_INJECT_WEIGHTS) ? b->injected : true;
}

bool lie_hcu_binding_valid(const lie_hcu_binding *b) {
    if (!b) return false;
    for (unsigned role = 0; role < LIE_HCU_ROLE_COUNT; ++role) {
        const lie_hcu_span *span = &b->spans[role];
        if (!enabled(b, role)) {
            if (span->data || span->bytes) return false;
            continue;
        }
        const uintptr_t address = (uintptr_t)span->data;
        const size_t alignment = role == LIE_HCU_WEIGHTS ? 8U : role == LIE_HCU_LOW ? 16U : 4U;
        if (!address || address % alignment || span->bytes < lie_hcu_required_bytes(role) ||
            address > UINTPTR_MAX - span->bytes) return false;
        for (unsigned prior = 0; prior < role; ++prior) {
            if (!enabled(b, prior)) continue;
            const uintptr_t before = (uintptr_t)b->spans[prior].data;
            /* All earlier spans have already passed the overflow check. */
            if (!(address + span->bytes <= before ||
                  before + b->spans[prior].bytes <= address)) return false;
        }
    }
    return true;
}

bool lie_qualify_hcu_submit(const lie_hcu_binding *b, unsigned candidate, void *queue) {
    if (candidate > 1U || !lie_hcu_binding_valid(b)) return false;
    return lie_qualify_hcu_subwave(candidate, b->spans[LIE_HCU_WEIGHTS].data,
        b->spans[LIE_HCU_LOW].data, b->spans[LIE_HCU_NORMALIZED].data,
        b->spans[LIE_HCU_INJECT_WEIGHTS].data, b->spans[LIE_HCU_MIXED].data,
        b->spans[LIE_HCU_INJECT].data, b->spans[LIE_HCU_GATES].data, queue);
}
