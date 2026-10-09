/* SPDX-License-Identifier: MIT */
#ifndef LIE_DIAGNOSTICS_INTERNAL_H
#define LIE_DIAGNOSTICS_INTERNAL_H
#include "lie/diagnostics.h"
void lie_diagnostics_add(lie_diagnostics_info *, uint64_t *, uint64_t);
uint64_t lie_diagnostics_service(lie_diagnostics_info *);
void lie_diagnostics_turn(lie_diagnostics_info *, uint64_t, uint64_t, bool);
#endif
