/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_DECODE_STAGE_COPY_H
#define LIE_QUAL_DECODE_STAGE_COPY_H
#include "activation_frontier_trace.h"

/* Used only in the standalone capture client linked with --wrap. */
bool lie_qual_decode_stages_begin(lie_qual_activation_trace *trace);
bool lie_qual_decode_stages_end(void);
#endif
