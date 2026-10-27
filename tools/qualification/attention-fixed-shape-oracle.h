/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_FIXED_SHAPE_ORACLE_H
#define LIE_QUALIFY_ATTENTION_FIXED_SHAPE_ORACLE_H
#include "attention-fixed-shape-data.h"

/* Independent FP64 mathematical oracle for generated synthetic heads only.
 * It is not a CPU model executor or a bit oracle for GPU rsqrt/sincos. Native
 * versus candidate full-output comparisons remain a separate GPU requirement.
 * Layout/RoPE contract: MIT Gufo-derived f16_projection_body.inc and rope.hpp,
 * inherited provenance third_party/gufo/qwen-f16-projection-port.json. */
enum { LIE_AQ_QUERY_ROLE, LIE_AQ_GATE_ROLE, LIE_AQ_KEY_ROLE, LIE_AQ_VALUE_ROLE };
typedef struct {
    unsigned role, head;
    uint32_t physical_row;
    double values[256];
} lie_aq_reference_head;
typedef struct {
    const lie_qwen_device_rope *rope; /* Host-only views for the oracle. */
    size_t position_words, frequency_words;
} lie_aq_reference_rope;

static inline bool lie_aq_reference_rope_valid(lie_aq_reference_rope r) {
    if (!r.rope) return !r.position_words && !r.frequency_words;
    const lie_qwen_device_rope *p=r.rope;
    if (!isfinite(p->lie_attention) || p->lie_attention<=0 ||
        p->prefix_length>LIE_AQ_MAX_KV_ROWS) return false;
    if (p->positions) {
        if (!p->prefix_length || r.position_words!=(size_t)p->prefix_length*3)
            return false;
    } else if (p->prefix_length || r.position_words) return false;
    if (p->lie_frequencies) {
        if (r.frequency_words!=32) return false;
        for (unsigned i=0;i<32;++i)
            if (!isfinite(p->lie_frequencies[i])) return false;
    } else if (r.frequency_words) return false;
    return true;
}

static inline double lie_aq_reference_position(lie_aq_reference_rope r,
    uint32_t physical, unsigned pair) {
    if (!r.rope) return (double)physical;
    if (physical>=r.rope->prefix_length)
        return (double)((int64_t)physical+r.rope->delta);
    const unsigned axis=(pair%3==1 && pair<33) ? 1 :
                        (pair%3==2 && pair<30) ? 2 : 0;
    return r.rope->positions[(size_t)physical*3+axis];
}

static inline bool lie_aq_reference_epilogue(const int32_t *numerators,
    unsigned projection_head, uint32_t physical, const float *gamma,
    float eps, float theta, lie_aq_reference_rope rope,
    lie_aq_reference_head *out) {
    if (!numerators || !out || projection_head>=52 ||
        physical>=LIE_AQ_MAX_KV_ROWS || !isfinite(theta) || theta<=0 ||
        !isfinite(eps) || eps<=0 || !lie_aq_reference_rope_valid(rope))
        return false;
    const unsigned role=projection_head<48 ?
        (projection_head%2 ? LIE_AQ_GATE_ROLE : LIE_AQ_QUERY_ROLE) :
        projection_head<50 ? LIE_AQ_KEY_ROLE : LIE_AQ_VALUE_ROLE;
    const bool normalized=role==LIE_AQ_QUERY_ROLE || role==LIE_AQ_KEY_ROLE;
    if (normalized && !gamma) return false;
    for (unsigned c=0;c<256;++c) {
        if (numerators[c]<-13107200 || numerators[c]>13107200 ||
            (normalized && !isfinite(gamma[c]))) return false;
    }
    lie_aq_reference_head result={0};
    result.role=role;
    result.head=projection_head<48 ? projection_head/2 : projection_head%2;
    result.physical_row=physical;
    double squares=0;
    for (unsigned c=0;c<256;++c) {
        result.values[c]=(double)numerators[c]/524288.0;
        squares+=result.values[c]*result.values[c];
    }
    if (normalized) {
        const double scale=1.0/sqrt(squares/256.0+(double)eps);
        for (unsigned c=0;c<256;++c) result.values[c]*=scale*(double)gamma[c];
        for (unsigned pair=0;pair<32;++pair) {
            const bool custom=rope.rope && rope.rope->lie_frequencies;
            const double frequency=custom && rope.rope->lie_rotary_dim==64 ?
                (double)rope.rope->lie_frequencies[pair] :
                pow((double)theta,-(double)pair/32.0);
            const double angle=lie_aq_reference_position(rope,physical,pair)*frequency;
            const double attention=custom ? rope.rope->lie_attention : 1.0;
            const double s=sin(angle)*attention, c=cos(angle)*attention;
            const double lo=result.values[pair], hi=result.values[pair+32];
            result.values[pair]=lo*c-hi*s;
            result.values[pair+32]=lo*s+hi*c;
        }
    }
    *out=result;
    return true;
}

typedef struct { size_t compared, mismatches; double maximum_absolute_error; }
    lie_aq_reference_errors;

static inline double lie_aq_reference_half(uint16_t bits) {
    const unsigned exponent=(bits>>10)&31u, fraction=bits&1023u;
    if (exponent==31) return NAN;
    const double value=exponent ? ldexp(1024.0+fraction,(int)exponent-25) :
                                 ldexp((double)fraction,-24);
    return bits&0x8000u ? -value : value;
}

/* Full-head mathematical error check, not a sparse sample or native-bit test.
 * A future GPU harness must calibrate its native error separately and compare
 * native/candidate arrays in full. No tolerance is silently selected here. */
static inline bool lie_aq_reference_match(const void *actual, size_t count,
    bool half_storage, const lie_aq_reference_head *reference,
    double absolute_limit, double relative_limit, lie_aq_reference_errors *out) {
    if (!actual || count!=256 || !reference || !out ||
        !isfinite(absolute_limit) || absolute_limit<0 ||
        !isfinite(relative_limit) || relative_limit<0) return false;
    lie_aq_reference_errors result={0};
    for (size_t i=0;i<count;++i) {
        const double expected=reference->values[i];
        if (!isfinite(expected)) return false;
        const double value=half_storage ?
            lie_aq_reference_half(((const uint16_t *)actual)[i]) :
            (double)((const float *)actual)[i];
        const double error=fabs(value-expected);
        ++result.compared;
        if (!isfinite(value) || error>absolute_limit+relative_limit*fabs(expected))
            ++result.mismatches;
        if (!isfinite(value)) result.maximum_absolute_error=INFINITY;
        else if (error>result.maximum_absolute_error) result.maximum_absolute_error=error;
    }
    *out=result;
    return result.mismatches==0;
}
#endif
