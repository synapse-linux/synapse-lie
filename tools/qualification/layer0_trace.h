/* SPDX-License-Identifier: MIT */
/* Private first-batch HC operand observation; no model evaluation on CPU. */
#ifndef LIE_QUAL_LAYER0_TRACE_H
#define LIE_QUAL_LAYER0_TRACE_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
enum lie_qual_layer0_role { LIE_QUAL_L0_EMBED, LIE_QUAL_L0_NORM,
    LIE_QUAL_L0_LOW, LIE_QUAL_L0_MIX, LIE_QUAL_L0_COUNT };
typedef bool (*lie_qual_layer0_writer)(void *,enum lie_qual_layer0_role,
    const float *,size_t);
typedef struct {
    float *scratch;
    lie_qual_layer0_writer write;
    void *context;
    void *pending_stream;
    uint32_t rows,source[LIE_QUAL_L0_COUNT];
    bool seen[LIE_QUAL_L0_COUNT],active,busy,failed,sealed,pending;
} lie_qual_layer0_trace;
/* Exact qualified geometry: first2048-token batch, last physical token2047;
 * hidden2560,HC4,rank320. Host rows are borrowed for this synchronous call.
 * A writer failure/reentry or wrong/incomplete order is sticky. */
size_t lie_qual_layer0_width(enum lie_qual_layer0_role);
const char *lie_qual_layer0_filename(enum lie_qual_layer0_role);
bool lie_qual_layer0_init(lie_qual_layer0_trace *,lie_qual_layer0_writer,void *);
bool lie_qual_layer0_begin(lie_qual_layer0_trace *);
bool lie_qual_layer0_add(lie_qual_layer0_trace *,enum lie_qual_layer0_role,
    const float *,size_t,uint32_t source);
bool lie_qual_layer0_finish(lie_qual_layer0_trace *);
/* Refusal retains all scratch while a borrowed GPU copy or writer is live.
 * Retire pending reads on the still-live stream before releasing the model. */
bool lie_qual_layer0_destroy(lie_qual_layer0_trace *);
/* Linker wrappers are bound only around the first complete prompt prefill.
 * No installed callback remains after unbind, including failure. */
void lie_qual_layer0_wrap_bind(lie_qual_layer0_trace *);
bool lie_qual_layer0_wrap_retire(lie_qual_layer0_trace *);
#endif
