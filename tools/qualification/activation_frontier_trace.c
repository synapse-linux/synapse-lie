/* SPDX-License-Identifier: MIT */
#include "activation_frontier_trace.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

bool lie_qual_activation_init(lie_qual_activation_trace *t,
    const lie_qual_activation_geometry *g, lie_qual_activation_writer write, void *ctx) {
    if (!t || !g || !write || g->layers != 48 || !g->width ||
        g->width > 32768 || !g->ffn_branches || g->ffn_branches > 16 ||
        g->position == UINT64_MAX || !g->max_bytes || g->max_bytes > 64u*1024u*1024u)
        return false;
    const uint64_t bytes = (uint64_t)g->layers*g->width*(1u+g->ffn_branches)*sizeof(float);
    if (bytes > g->max_bytes) return false;
    *t = (lie_qual_activation_trace){.geometry=*g,.write=write,.context=ctx,.initialized=true};
    return true;
}

bool lie_qual_activation_add(lie_qual_activation_trace *t, uint32_t layer,
    enum lie_qual_activation_component component, uint64_t position,
    const float *values, size_t count) {
    if (!t || !t->initialized || t->failed || t->sealed) return false;
    if (t->writing) { t->failed=true; return false; }
    const uint32_t branches = component == LIE_QUAL_FFN ? t->geometry.ffn_branches : 1u;
    const uint64_t needed = (uint64_t)t->geometry.width*branches;
    if ((component != LIE_QUAL_ATTN && component != LIE_QUAL_FFN) ||
        layer >= t->geometry.layers || position != t->geometry.position ||
        !values || count != needed || (t->seen[layer] & component) ||
        t->bytes > t->geometry.max_bytes ||
        needed*sizeof(float) > t->geometry.max_bytes-t->bytes) {
        t->failed = true; return false;
    }
    for (size_t i=0;i<count;++i) if (!isfinite(values[i])) {
        t->failed = true; return false;
    }
    t->writing=true;
    bool written=t->write(t->context,layer,component,values,count);
    t->writing=false;
    if (!written || t->failed) {
        t->failed = true; return false;
    }
    t->seen[layer] |= (unsigned char)component;
    t->bytes += needed*sizeof(float); ++t->rows;
    return true;
}

bool lie_qual_activation_finish(lie_qual_activation_trace *t) {
    if (!t || !t->initialized || t->sealed) return false;
    t->sealed = true;
    if (t->rows != 2*t->geometry.layers) t->failed = true;
    for (uint32_t i=0;i<t->geometry.layers;++i)
        if (t->seen[i] != (LIE_QUAL_ATTN|LIE_QUAL_FFN)) t->failed = true;
    return !t->failed;
}

bool lie_qual_activation_filename(char *out, size_t capacity, uint32_t layer,
    enum lie_qual_activation_component component) {
    if (!out || !capacity || layer >= 48 ||
        (component != LIE_QUAL_ATTN && component != LIE_QUAL_FFN)) return false;
    int n=snprintf(out,capacity,"activation-%02u-%s.f32",layer,
                   component==LIE_QUAL_ATTN?"attention":"ffn");
    return n>0 && (size_t)n<capacity;
}
