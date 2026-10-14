/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/gguf.h"
#include <math.h>
#include <stdio.h>

enum { HIDDEN = 2560u, STREAMS = 4u, WIDE = HIDDEN * STREAMS,
       LOW = 320u, PSS_CHUNKS = HIDDEN / 256u };

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static lie_status invalid_span(lie_error *e,const char *name,lie_cuda_span span,
    uint64_t required,unsigned alignment) {
    if(e)snprintf(e->message,sizeof(e->message),
        "Invalid Qwen4Exp HC %s span: data=%p bytes=%llu required=%llu alignment=%u",
        name,span.data,(unsigned long long)span.bytes,
        (unsigned long long)required,alignment);
    return LIE_INVALID;
}
static int multiply(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}
static int view_bytes(const lie_cuda_qwen4exp_tensor_view *v, uint32_t k,
                      uint32_t n, uint64_t *bytes, unsigned *alignment) {
    if (!v || !v->encoded.data || v->rank != 2 ||
        v->dimensions[0] != k || v->dimensions[1] != n) return 0;
    switch (v->type) {
        case LIE_GGUF_Q8_0:
            if (k % 32u) return 0;
            *bytes = (uint64_t)n * (k / 32u) * 34u;
            *alignment = 2u;
            return 1;
        case LIE_GGUF_F16:
        case LIE_GGUF_BF16:
            *bytes = (uint64_t)k * n * 2u;
            *alignment = 2u;
            return 1;
        case LIE_GGUF_F32:
            *bytes = (uint64_t)k * n * 4u;
            *alignment = 4u;
            return 1;
        default:
            return 0;
    }
}
static int norm_view_bytes(const lie_cuda_qwen4exp_tensor_view *v,
                           uint64_t *bytes, unsigned *alignment) {
    if (!v) return 0;
    if (v->rank == 1 && v->dimensions[0] == WIDE) {
        lie_cuda_qwen4exp_tensor_view grouped = *v;
        grouped.rank = 2;
        grouped.dimensions[0] = HIDDEN;
        grouped.dimensions[1] = STREAMS;
        return view_bytes(&grouped, HIDDEN, STREAMS, bytes, alignment);
    }
    return view_bytes(v, HIDDEN, STREAMS, bytes, alignment);
}
static int empty_view(const lie_cuda_qwen4exp_tensor_view *v) {
    if(!v)return 1;
    if(v->encoded.data||v->encoded.bytes||v->type||v->rank)return 0;
    for(unsigned i=0;i<LIE_GGUF_RANK_LIMIT;++i)if(v->dimensions[i])return 0;
    return 1;
}
int lie_cuda_qwen4exp_hc_readout_fused_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *a) {
    return a && a->rows && a->rows<=16u && a->has_inject<=1u &&
        a->down.type==LIE_GGUF_Q8_0 && a->down.rank==2u &&
        a->down.dimensions[0]==WIDE && a->down.dimensions[1]==LOW &&
        a->up.type==LIE_GGUF_Q8_0 && a->up.rank==2u &&
        a->up.dimensions[0]==LOW && a->up.dimensions[1]==WIDE &&
        (a->has_inject?
            (a->inject_weight.type==LIE_GGUF_F16&&a->inject_weight.rank==2u&&
             a->inject_weight.dimensions[0]==WIDE&&
             a->inject_weight.dimensions[1]==STREAMS):
            empty_view(&a->inject_weight));
}
static int span_valid(lie_cuda_span s, uint64_t bytes, unsigned alignment) {
    uintptr_t p = (uintptr_t)s.data;
    return p && p % alignment == 0 && bytes <= s.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}
int lie_cuda_qwen4exp_hc_readout_q8_upmix_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *a) {
    return a && a->rows && a->up.type==LIE_GGUF_Q8_0 && a->up.rank==2u &&
        a->up.dimensions[0]==LOW && a->up.dimensions[1]==WIDE;
}
int lie_cuda_qwen4exp_hc_readout_upmix_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *a) {
    return a && a->rows &&
        (a->up.type==LIE_GGUF_Q8_0 || a->up.type==LIE_GGUF_F16) &&
        a->up.rank==2u && a->up.dimensions[0]==LOW && a->up.dimensions[1]==WIDE;
}
static int overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}

lie_status lie_cuda_qwen4exp_hc_readout_plan(
    const lie_cuda_qwen4exp_hc_readout_args *a,
    lie_cuda_qwen4exp_hc_readout_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_args selected;
    if(a){selected=lie_cuda_qwen4exp_hc_readout_resolve(*a);a=&selected;}

    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_HC_READOUT_ABI ||
        a->struct_bytes != sizeof(*a) || a->mode>LIE_CUDA_QMM_PREFILL || !a->rows || a->rows > 65535u / 11u ||
        a->has_inject>1u ||
        !a->stream || !isfinite(a->epsilon) || a->epsilon <= 0.f)
        return invalid(e, "Invalid Qwen4Exp HC readout ABI, rows, stream or epsilon");
    const uint64_t norm_dims[2] = {HIDDEN, STREAMS};
    const uint64_t down_dims[2] = {WIDE, LOW};
    const uint64_t up_dims[2] = {LOW, WIDE};
    if (!((a->norm.rank == 1 && a->norm.dimensions[0] == WIDE) ||
          (a->norm.rank == 2 && a->norm.dimensions[0] == norm_dims[0] &&
           a->norm.dimensions[1] == norm_dims[1])) ||
        (!a->has_inject&&!empty_view(&a->inject_weight)))
        return invalid(e, "Qwen4Exp HC norm or optional inject tensor view differs from the profile");
    if(a->has_inject && ((a->inject_weight.type!=LIE_GGUF_F16&&a->inject_weight.type!=LIE_GGUF_Q8_0) ||
       a->inject_weight.rank!=2 || a->inject_weight.dimensions[0]!=WIDE ||
       a->inject_weight.dimensions[1]!=STREAMS))
        return invalid(e,"Qwen4Exp layer inject tensor view differs from supported F16/Q8 HC profile");
    uint64_t norm_bytes, down_bytes, up_bytes, inject_bytes;
    unsigned norm_alignment, down_alignment, up_alignment, inject_alignment;
    if (!norm_view_bytes(&a->norm, &norm_bytes, &norm_alignment) ||
        !view_bytes(&a->down, WIDE, LOW, &down_bytes, &down_alignment) ||
        !view_bytes(&a->up, LOW, WIDE, &up_bytes, &up_alignment) ||
        (a->has_inject&&!view_bytes(&a->inject_weight,WIDE,STREAMS,
                                    &inject_bytes,&inject_alignment)))
        return invalid(e, "Qwen4Exp HC projection source formats or dimensions are unsupported");
    if(!a->has_inject) { inject_bytes=0;inject_alignment=2u; }
    uint64_t rows = a->rows, wide_elements, pss_elements;
    if (!multiply(rows, WIDE, &wide_elements) ||
        !multiply(rows, PSS_CHUNKS * STREAMS, &pss_elements) ||
        wide_elements > UINT64_MAX / 2u || pss_elements > UINT64_MAX / 4u ||
        rows > UINT64_MAX / LOW / 4u || rows > UINT64_MAX / STREAMS / 4u ||
        rows > UINT64_MAX / HIDDEN / 2u ||
        (a->has_inject&&rows>UINT64_MAX/STREAMS/2u))
        return invalid(e, "Qwen4Exp HC readout extent overflows");
    *out = (lie_cuda_qwen4exp_hc_readout_sizes){
        .norm_weight_bytes = norm_bytes, .down_weight_bytes = down_bytes,
        .up_weight_bytes = up_bytes, .inject_weight_bytes = inject_bytes,
        .h_bytes = wide_elements * 2u, .pss_bytes = pss_elements * 4u,
        .normed_bytes = wide_elements * 2u, .down_logits_bytes = rows * LOW * 4u,
        .inject_logits_bytes = a->has_inject?rows * STREAMS * 4u:0u,
        .activation_bytes = rows * LOW * 2u,
        .up_output_bytes = lie_cuda_qwen4exp_hc_readout_upmix_eligible(a) &&
            !a->up_output.data && !a->up_output.bytes ? 0u : wide_elements * 2u,
        .mixed_bytes = rows * HIDDEN * 2u,
        .injection_bytes = a->has_inject?rows * STREAMS * 2u:0u
    };
    (void)norm_alignment; (void)down_alignment; (void)up_alignment;
    (void)inject_alignment;
    (void)down_dims; (void)up_dims;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_hc_readout_validate(
    const lie_cuda_qwen4exp_hc_readout_args *a,
    lie_cuda_qwen4exp_hc_readout_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_args selected;
    if(a){selected=lie_cuda_qwen4exp_hc_readout_resolve(*a);a=&selected;}

    lie_cuda_qwen4exp_hc_readout_sizes s;
    lie_status st = lie_cuda_qwen4exp_hc_readout_plan(a, &s, e);
    if (st != LIE_OK) return st;
    uint64_t norm_bytes=0, down_bytes=0, up_bytes=0, inject_bytes=0;
    unsigned norm_alignment=2u, down_alignment=2u, up_alignment=2u,
             inject_alignment=2u;
    if(!norm_view_bytes(&a->norm,&norm_bytes,&norm_alignment) ||
       !view_bytes(&a->down,WIDE,LOW,&down_bytes,&down_alignment) ||
       !view_bytes(&a->up,LOW,WIDE,&up_bytes,&up_alignment) ||
       (a->has_inject&&!view_bytes(&a->inject_weight,WIDE,STREAMS,
                                   &inject_bytes,&inject_alignment)))
        return invalid(e,"Qwen4Exp HC readout tensor views changed after planning");
    const lie_cuda_span spans[] = {a->norm.encoded, a->down.encoded,
        a->up.encoded, a->inject_weight.encoded, a->h, a->pss, a->normed,
        a->down_logits, a->inject_logits, a->activations, a->up_output,
        a->mixed, a->injection,a->q8_partials};
    const uint64_t bytes[] = {s.norm_weight_bytes, s.down_weight_bytes,
        s.up_weight_bytes, s.inject_weight_bytes, s.h_bytes, s.pss_bytes,
        s.normed_bytes, s.down_logits_bytes, s.inject_logits_bytes,
        s.activation_bytes, s.up_output_bytes, s.mixed_bytes, s.injection_bytes,
        a->q8_partials.bytes};
    const char *const names[]={"norm_weight","down_weight","up_weight",
        "inject_weight","h","pss","normed","down_logits","inject_logits",
        "activations","up_output","mixed","injection","q8_partials"};
    const unsigned alignment[] = {norm_alignment, down_alignment, up_alignment,
        inject_alignment, 16u, 4u, 16u, 4u, 4u, 2u, 16u, 16u, 2u,4u};
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i) {
        if(!bytes[i]) {
            if(spans[i].data||spans[i].bytes)
                return invalid(e,"Disabled Qwen4Exp HC workspace spans must be empty");
            continue;
        }
        if (!span_valid(spans[i], bytes[i], alignment[i]))
            return invalid_span(e,names[i],spans[i],bytes[i],alignment[i]);
        for (size_t j = 0; j < i; ++j)
            if (overlaps(spans[i], bytes[i], spans[j], bytes[j]))
                return invalid(e, "Qwen4Exp HC readout buffers overlap");
    }
    *out = s;
    return LIE_OK;
}
