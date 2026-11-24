/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_UP_SUBWAVE_BINDING_H
#define LIE_QUALIFICATION_HC_UP_SUBWAVE_BINDING_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Qualification-only fixed C1 contract; no model or production selection. */
enum lie_hcu_role {
    LIE_HCU_WEIGHTS, LIE_HCU_LOW, LIE_HCU_NORMALIZED, LIE_HCU_INJECT_WEIGHTS,
    LIE_HCU_MIXED, LIE_HCU_INJECT, LIE_HCU_GATES, LIE_HCU_ROLE_COUNT
};
typedef struct lie_hcu_span { void *data; size_t bytes; } lie_hcu_span;
typedef struct lie_hcu_binding {
    lie_hcu_span spans[LIE_HCU_ROLE_COUNT];
    bool injected;
    bool witness;
} lie_hcu_binding;

#ifdef __cplusplus
extern "C" {
#endif
size_t lie_hcu_required_bytes(unsigned role);
bool lie_hcu_binding_valid(const lie_hcu_binding *);
bool lie_qualify_hcu_submit(const lie_hcu_binding *, unsigned candidate, void *queue);
#ifdef __cplusplus
}
#endif
#endif
