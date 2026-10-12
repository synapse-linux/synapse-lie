/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_ple.h"
#include "cuda_ple_internal.h"
#include <stdio.h>

enum { HIDDEN=2560u,WIDE=10240u,PLE_HEADS=16u,PLE_DIM=160u,
       PLE_TAPS=4u,PLE_DILATION=3u };
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int span(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && !(p%alignment) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-p;
}
static int empty(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int unused_qmm(const lie_cuda_qmm_args *q) {
    return q && !q->abi_version && !q->struct_bytes && !q->m && !q->n && !q->k &&
        !q->input_stride && !q->mode && !q->output_f32 && !q->tile && !q->stream &&
        empty(q->x) && empty(q->words) && empty(q->scales) && empty(q->biases) &&
        empty(q->sums) && empty(q->output) && !q->kernel_setup && empty(q->partials);
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static int q8_view(const lie_cuda_qwen4exp_tensor_view *v,uint64_t k,uint64_t n,
                   uint64_t *bytes) {
    if(!v || !v->encoded.data || v->type!=LIE_GGUF_Q8_0 || v->rank!=2 ||
       v->dimensions[0]!=k || v->dimensions[1]!=n || !k || k%32u)return 0;
    if(n>UINT64_MAX/(k/32u)/34u)return 0;
    *bytes=n*(k/32u)*34u;
    return *bytes<=v->encoded.bytes;
}
static int typed_span_overlap(const lie_cuda_qwen4exp_tensor_view *w,uint64_t bytes,
                              lie_cuda_span b,uint64_t bn) {
    return overlap(w->encoded,bytes,b,bn);
}

lie_status lie_cuda_qwen4exp_ple_validate(const lie_cuda_qwen4exp_ple_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_QWEN4EXP_PLE_ABI ||
       a->struct_bytes!=sizeof(*a))
        return invalid(e,"Invalid Qwen4Exp PLE ABI");
    const lie_cuda_ple_args *p=&a->ple;
    if(p->table_bits!=16 || p->embedding_scale!=1.f || p->dims!=HIDDEN ||
       p->streams!=4 || p->heads!=PLE_HEADS || p->head_dim!=PLE_DIM ||
       p->taps!=PLE_TAPS || p->dilation!=PLE_DILATION || !p->stream ||
       a->keep>p->rows)
        return invalid(e,"Qwen4Exp PLE geometry or BF16 source scale differs from Antirez");
    if(!unused_qmm(&p->key) || !unused_qmm(&p->value))
        return invalid(e,"Qwen4Exp PLE direct Q8_0 projections require empty legacy QMM descriptors");
    lie_cuda_ple_sizes z;
    lie_status s=lie_cuda_ple_layout(p,&z,e);if(s!=LIE_OK)return s;
    uint64_t key_bytes,value_bytes;
    if(!q8_view(&a->key_weight,HIDDEN,WIDE,&key_bytes) ||
       !q8_view(&a->value_weight,HIDDEN,HIDDEN,&value_bytes))
        return invalid(e,"Qwen4Exp PLE dense projections must retain their Q8_0 tensors");
    if(!empty(p->buffers[LIE_PLE_SCALES]) || !empty(p->buffers[LIE_PLE_BIASES]))
        return invalid(e,"BF16 Qwen4Exp PLE table has no affine scale or bias plane");
    const unsigned align[LIE_PLE_BUFFER_COUNT]={
        2,2,2,16,4,16,16,16,4,4,4,2,16,16,4,16,16,4,4,4,4};
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i) {
        uint64_t bytes=z.bytes[i];
        if(!bytes) {
            if(!empty(p->buffers[i]))return invalid(e,"Unused Qwen4Exp PLE plane must be empty");
            continue;
        }
        if(!span(p->buffers[i],bytes,align[i]))
            return invalid(e,"Invalid Qwen4Exp PLE device span");
    }
    if(p->buffers[LIE_PLE_H].data!=p->buffers[LIE_PLE_OUT].data ||
       p->buffers[LIE_PLE_H].bytes!=p->buffers[LIE_PLE_OUT].bytes)
        return invalid(e,"Qwen4Exp PLE requires the TensorFold in-place residual");
    if(!span(a->tail_candidate,z.bytes[LIE_PLE_TAIL],16))
        return invalid(e,"Invalid Qwen4Exp PLE candidate tail");
    if((a->q8_partials.data==NULL)!=(a->q8_partials.bytes==0u))
        return invalid(e,"Invalid Qwen4Exp PLE Q8 partial scratch loan");
    for(unsigned i=0;i<LIE_PLE_BUFFER_COUNT;++i) {
        uint64_t ib=z.bytes[i];if(!ib)continue;
        if(overlap(p->buffers[i],ib,a->tail_candidate,z.bytes[LIE_PLE_TAIL]) ||
           typed_span_overlap(&a->key_weight,key_bytes,p->buffers[i],ib) ||
           typed_span_overlap(&a->value_weight,value_bytes,p->buffers[i],ib) ||
           overlap(p->buffers[i],ib,a->q8_partials,a->q8_partials.bytes))
            return invalid(e,"Qwen4Exp PLE weights, candidate tail and workspaces overlap");
        for(unsigned j=0;j<i;++j) {
            uint64_t jb=z.bytes[j];if(!jb)continue;
            if(overlap(p->buffers[i],ib,p->buffers[j],jb) &&
               !(i==LIE_PLE_OUT && j==LIE_PLE_H &&
                 p->buffers[i].data==p->buffers[j].data && ib==jb))
                return invalid(e,"Qwen4Exp PLE workspaces overlap");
        }
    }
    if(overlap(a->tail_candidate,z.bytes[LIE_PLE_TAIL],
               a->key_weight.encoded,key_bytes) ||
       overlap(a->tail_candidate,z.bytes[LIE_PLE_TAIL],
               a->value_weight.encoded,value_bytes) ||
       overlap(a->tail_candidate,z.bytes[LIE_PLE_TAIL],
               a->q8_partials,a->q8_partials.bytes) ||
       overlap(a->q8_partials,a->q8_partials.bytes,
               a->key_weight.encoded,key_bytes) ||
       overlap(a->q8_partials,a->q8_partials.bytes,
               a->value_weight.encoded,value_bytes) ||
       overlap(a->key_weight.encoded,key_bytes,a->value_weight.encoded,value_bytes))
        return invalid(e,"Qwen4Exp PLE model weights or candidate tail overlap");
    if(p->buffers[LIE_PLE_UPSTREAM_STATUS].bytes<4 ||
       !span(p->buffers[LIE_PLE_UPSTREAM_STATUS],4,4))
        return invalid(e,"Qwen4Exp PLE requires a separate U32 upstream status");
    s=lie_cuda_qwen4exp_dense_mm_guarded_validate(&a->key_weight,p->rows,HIDDEN,
        p->buffers[LIE_PLE_X],p->buffers[LIE_PLE_KEYS],0,p->stream,
        p->buffers[LIE_PLE_EMBED_STATUS],e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_validate(&a->value_weight,p->rows,HIDDEN,
        p->buffers[LIE_PLE_X],p->buffers[LIE_PLE_VALUES],0,p->stream,
        p->buffers[LIE_PLE_EMBED_STATUS],e);if(s!=LIE_OK)return s;
    *out=(lie_cuda_qwen4exp_ple_sizes){.key_weight_bytes=key_bytes,
        .value_weight_bytes=value_bytes,.input_bytes=z.bytes[LIE_PLE_X],
        .tail_candidate_bytes=z.bytes[LIE_PLE_TAIL],.ple=z};
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_ple_enqueue(const lie_cuda_qwen4exp_ple_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_ple_sizes z;
    lie_status s=lie_cuda_qwen4exp_ple_validate(a,&z,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_embed(&a->ple,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&a->key_weight,
        a->ple.rows,HIDDEN,
        a->ple.buffers[LIE_PLE_X],a->ple.buffers[LIE_PLE_KEYS],0,a->ple.stream,
        a->ple.buffers[LIE_PLE_EMBED_STATUS],a->q8_partials,a->ple.mode,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&a->value_weight,
        a->ple.rows,HIDDEN,
        a->ple.buffers[LIE_PLE_X],a->ple.buffers[LIE_PLE_VALUES],0,a->ple.stream,
        a->ple.buffers[LIE_PLE_EMBED_STATUS],a->q8_partials,a->ple.mode,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_gate(&a->ple,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_conv(&a->ple,e);if(s!=LIE_OK)return s;
    return lie_cuda_ple_prefix(&a->ple,a->keep,a->tail_candidate,e);
}

static int cohort_span_ok(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%alignment==0&&bytes<=s.bytes&&bytes<=UINTPTR_MAX-p;
}
static lie_cuda_span row_slice(lie_cuda_span s,uint64_t offset,uint64_t bytes) {
    return (lie_cuda_span){(void *)((uintptr_t)s.data+(uintptr_t)offset),bytes};
}
static int cohort_overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    return overlap(a,an,b,bn);
}

lie_status lie_cuda_qwen4exp_ple_cohort_validate(
    const lie_cuda_qwen4exp_ple_cohort_args *a,
    lie_cuda_qwen4exp_ple_sizes *out,lie_error *e) {
    if(!a||!out||(uintptr_t)a%_Alignof(lie_cuda_qwen4exp_ple_cohort_args)||
       a->abi_version!=LIE_CUDA_QWEN4EXP_PLE_COHORT_ABI||
       a->struct_bytes!=sizeof(*a)||a->reserved||!a->segments||
       (uintptr_t)a->segments%_Alignof(lie_cuda_qwen4exp_ple_cohort_segment)||
       !a->segment_count||a->segment_count>LIE_CUDA_QWEN4EXP_PLE_COHORT_MAX_SEGMENTS||
       (uintptr_t)a->segments>UINTPTR_MAX-(uint64_t)a->segment_count*sizeof(*a->segments))
        return invalid(e,"Invalid Qwen4Exp PLE cohort descriptor");
    const lie_cuda_qwen4exp_ple_cohort_segment *segments=a->segments;
    if(segments[0].row_offset||segments[0].reserved||!segments[0].rows||
       segments[0].keep>segments[0].rows)
        return invalid(e,"Qwen4Exp PLE cohort must begin with a valid row segment");

    lie_cuda_qwen4exp_ple_args probe=a->layer;
    probe.keep=segments[0].keep;
    probe.tail_candidate=segments[0].candidate;
    probe.ple.buffers[LIE_PLE_TAIL]=segments[0].tail;
    if(probe.ple.buffers[LIE_PLE_STATUS].data!=segments[0].status.data||
       probe.ple.buffers[LIE_PLE_STATUS].bytes<sizeof(uint32_t)||
       segments[0].status.bytes<sizeof(uint32_t))
        return invalid(e,"Qwen4Exp PLE cohort first status must be the layer status loan");
    lie_cuda_qwen4exp_ple_sizes z;
    lie_status status=lie_cuda_qwen4exp_ple_validate(&probe,&z,e);
    if(status!=LIE_OK)return status;
    const uint64_t tail_bytes=z.tail_candidate_bytes;
    const uint64_t h_row=(uint64_t)probe.ple.dims*probe.ple.streams*2u;
    const uint64_t pss_row=(uint64_t)probe.ple.streams*sizeof(float);
    const uint32_t total_rows=probe.ple.rows;
    uint32_t next_row=0;
    for(uint32_t i=0;i<a->segment_count;++i) {
        const lie_cuda_qwen4exp_ple_cohort_segment *s=segments+i;
        if(s->reserved||s->row_offset!=next_row||!s->rows||s->keep>s->rows||
           s->rows>total_rows-next_row||!cohort_span_ok(s->tail,tail_bytes,16)||
           !cohort_span_ok(s->candidate,tail_bytes,16)||
           !cohort_span_ok(s->status,sizeof(uint32_t),4)||
           cohort_overlap(s->tail,tail_bytes,s->candidate,tail_bytes)||
           cohort_overlap(s->tail,tail_bytes,s->status,sizeof(uint32_t))||
           cohort_overlap(s->candidate,tail_bytes,s->status,sizeof(uint32_t)))
            return invalid(e,"Invalid Qwen4Exp PLE cohort segment or state loans");
        for(unsigned f=0;f<LIE_PLE_BUFFER_COUNT;++f) {
            uint64_t bytes=z.ple.bytes[f];if(!bytes)continue;
            if(!((i==0u)&&(f==LIE_PLE_TAIL||f==LIE_PLE_STATUS))&&
               (cohort_overlap(s->tail,tail_bytes,probe.ple.buffers[f],bytes)||
                cohort_overlap(s->candidate,tail_bytes,probe.ple.buffers[f],bytes)||
                cohort_overlap(s->status,sizeof(uint32_t),probe.ple.buffers[f],bytes)))
                return invalid(e,"Qwen4Exp PLE cohort state aliases shared PLE workspaces");
        }
        if(cohort_overlap(s->tail,tail_bytes,probe.key_weight.encoded,z.key_weight_bytes)||
           cohort_overlap(s->candidate,tail_bytes,probe.key_weight.encoded,z.key_weight_bytes)||
           cohort_overlap(s->status,sizeof(uint32_t),probe.key_weight.encoded,z.key_weight_bytes)||
           cohort_overlap(s->tail,tail_bytes,probe.value_weight.encoded,z.value_weight_bytes)||
           cohort_overlap(s->candidate,tail_bytes,probe.value_weight.encoded,z.value_weight_bytes)||
           cohort_overlap(s->status,sizeof(uint32_t),probe.value_weight.encoded,z.value_weight_bytes)||
           cohort_overlap(s->tail,tail_bytes,probe.q8_partials,probe.q8_partials.bytes)||
           cohort_overlap(s->candidate,tail_bytes,probe.q8_partials,probe.q8_partials.bytes)||
           cohort_overlap(s->status,sizeof(uint32_t),probe.q8_partials,probe.q8_partials.bytes))
            return invalid(e,"Qwen4Exp PLE cohort state aliases model or projection operands");
        for(uint32_t j=0;j<i;++j) {
            const lie_cuda_qwen4exp_ple_cohort_segment *p=segments+j;
            if(cohort_overlap(s->tail,tail_bytes,p->tail,tail_bytes)||
               cohort_overlap(s->tail,tail_bytes,p->candidate,tail_bytes)||
               cohort_overlap(s->tail,tail_bytes,p->status,sizeof(uint32_t))||
               cohort_overlap(s->candidate,tail_bytes,p->tail,tail_bytes)||
               cohort_overlap(s->candidate,tail_bytes,p->candidate,tail_bytes)||
               cohort_overlap(s->candidate,tail_bytes,p->status,sizeof(uint32_t))||
               cohort_overlap(s->status,sizeof(uint32_t),p->tail,tail_bytes)||
               cohort_overlap(s->status,sizeof(uint32_t),p->candidate,tail_bytes)||
               cohort_overlap(s->status,sizeof(uint32_t),p->status,sizeof(uint32_t)))
                return invalid(e,"Qwen4Exp PLE cohort slots share tail, candidate or status storage");
        }
        next_row+=s->rows;
    }
    if(next_row!=total_rows||!h_row||!pss_row)
        return invalid(e,"Qwen4Exp PLE cohort segments do not cover all rows");
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_ple_cohort_enqueue(
    const lie_cuda_qwen4exp_ple_cohort_args *a,lie_error *e) {
    lie_cuda_qwen4exp_ple_sizes z;
    lie_status s=lie_cuda_qwen4exp_ple_cohort_validate(a,&z,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen4exp_ple_args *layer=&a->layer;
    s=lie_cuda_ple_embed(&layer->ple,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&layer->key_weight,
        layer->ple.rows,HIDDEN,layer->ple.buffers[LIE_PLE_X],
        layer->ple.buffers[LIE_PLE_KEYS],0,layer->ple.stream,
        layer->ple.buffers[LIE_PLE_EMBED_STATUS],layer->q8_partials,
        layer->ple.mode,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_guarded_enqueue_with_partials_mode(&layer->value_weight,
        layer->ple.rows,HIDDEN,layer->ple.buffers[LIE_PLE_X],
        layer->ple.buffers[LIE_PLE_VALUES],0,layer->ple.stream,
        layer->ple.buffers[LIE_PLE_EMBED_STATUS],layer->q8_partials,
        layer->ple.mode,e);if(s!=LIE_OK)return s;
    s=lie_cuda_ple_gate(&layer->ple,e);if(s!=LIE_OK)return s;
    const uint64_t h_row=(uint64_t)layer->ple.dims*layer->ple.streams*2u;
    const uint64_t pss_row=(uint64_t)layer->ple.streams*sizeof(float);
    for(uint32_t i=0;i<a->segment_count;++i) {
        const lie_cuda_qwen4exp_ple_cohort_segment *segment=a->segments+i;
        lie_cuda_ple_args one=layer->ple;one.rows=segment->rows;
        one.buffers[LIE_PLE_H]=row_slice(layer->ple.buffers[LIE_PLE_H],
            (uint64_t)segment->row_offset*h_row,(uint64_t)segment->rows*h_row);
        one.buffers[LIE_PLE_GATED]=row_slice(layer->ple.buffers[LIE_PLE_GATED],
            (uint64_t)segment->row_offset*h_row,(uint64_t)segment->rows*h_row);
        one.buffers[LIE_PLE_OUT]=row_slice(layer->ple.buffers[LIE_PLE_OUT],
            (uint64_t)segment->row_offset*h_row,(uint64_t)segment->rows*h_row);
        one.buffers[LIE_PLE_NROW]=row_slice(layer->ple.buffers[LIE_PLE_NROW],
            (uint64_t)segment->row_offset*h_row,(uint64_t)segment->rows*h_row);
        one.buffers[LIE_PLE_PSS]=row_slice(layer->ple.buffers[LIE_PLE_PSS],
            (uint64_t)segment->row_offset*pss_row,(uint64_t)segment->rows*pss_row);
        one.buffers[LIE_PLE_TAIL]=segment->tail;
        one.buffers[LIE_PLE_STATUS]=segment->status;
        s=lie_cuda_ple_conv(&one,e);if(s!=LIE_OK)return s;
        s=lie_cuda_ple_prefix(&one,segment->keep,segment->candidate,e);
        if(s!=LIE_OK)return s;
    }
    (void)z;return LIE_OK;
}
