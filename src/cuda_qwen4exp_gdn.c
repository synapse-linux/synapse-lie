/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::GatedDeltaNet composition.
 * LIE retains source Q8_0 matrices and owns state and resource admission. */
#include "lie/cuda_qwen4exp_gdn.h"
#include "lie/cuda_qwen4exp_gdn_cycle.h"
#include "cuda_qwen4exp_gdn_internal.h"
#include "cuda_gdn_internal.h"
#include "lie/gguf.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { HIDDEN=2560, NK=16, NV=48, HEAD=128, CHANNELS=(2*NK+NV)*HEAD,
       VALUE=NV*HEAD, PROJECTION=CHANNELS+VALUE+2*NV };

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status invalid_field(lie_error *e,const char *field) {
    if(e)snprintf(e->message,sizeof(e->message),
        "Invalid Qwen4Exp GDN field: %s",field);
    return LIE_INVALID;
}
static int overlap(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static int present(lie_cuda_span s,uint64_t bytes,unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p&&p%alignment==0&&bytes<=s.bytes&&bytes<=SIZE_MAX&&bytes<=UINTPTR_MAX-p;
}
static int empty(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int shape(const lie_cuda_qwen4exp_tensor_view *v,uint32_t rank,
                 uint64_t d0,uint64_t d1) {
    return v&&v->encoded.data&&v->rank==rank&&v->dimensions[0]==d0&&
           (rank==1||v->dimensions[1]==d1);
}
static int dense(const lie_cuda_qwen4exp_tensor_view *v) {
    return v&&(v->type==LIE_GGUF_Q8_0||v->type==LIE_GGUF_BF16||
               v->type==LIE_GGUF_F16||v->type==LIE_GGUF_F32);
}
/* One projection for homogeneous Q8; two typed projections for Q8/F32.
 * Native F32 beta/alpha remain raw F32, using the existing dense operator. */
static lie_status joint_projection(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_tensor_view *out,lie_cuda_qwen4exp_tensor_view *rates,
    lie_error *e) {
    const lie_cuda_qwen4exp_tensor_view *views[]={&a->qkv,&a->gate,&a->beta,&a->alpha};
    const uint32_t columns[]={CHANNELS,VALUE,NV,NV};
    uint32_t native=a->beta.type;
    if(a->qkv.type!=LIE_GGUF_Q8_0 || a->gate.type!=LIE_GGUF_Q8_0 ||
       (native!=LIE_GGUF_Q8_0 && native!=LIE_GGUF_F32) || a->alpha.type!=native)
        return invalid(e,"Joint GDN requires original Q8 qkv/z and matching Q8 or F32 beta/alpha");
    uintptr_t base=(uintptr_t)a->qkv.encoded.data;uint64_t bytes=0,q8_bytes=0;
    for(unsigned i=0;i<4;++i) {
        uint64_t width=views[i]->type==LIE_GGUF_Q8_0?
            (uint64_t)columns[i]*(HIDDEN/32u)*34u:(uint64_t)columns[i]*HIDDEN*4u;
        unsigned alignment=views[i]->type==LIE_GGUF_Q8_0?2u:4u;
        if(!present(views[i]->encoded,width,alignment) || views[i]->encoded.bytes!=width ||
           bytes>UINTPTR_MAX-base || (uintptr_t)views[i]->encoded.data!=base+bytes ||
           width>UINTPTR_MAX-base-bytes)
            return invalid(e,"Joint GDN projection requires exact adjacent original typed views");
        bytes+=width;if(i==1)q8_bytes=bytes;
    }
    lie_cuda_qwen4exp_tensor_view v=a->qkv,r={0};
    if(native==LIE_GGUF_Q8_0) {v.encoded.bytes=bytes;v.dimensions[1]=PROJECTION;}
    else {
        v.encoded.bytes=q8_bytes;v.dimensions[1]=CHANNELS+VALUE;
        r=a->beta;r.encoded.bytes=bytes-q8_bytes;r.dimensions[1]=2u*NV;
    }
    v.packed_q8_codes=(lie_cuda_span){0};v.packed_q8_scales=(lie_cuda_span){0};
    r.packed_q8_codes=(lie_cuda_span){0};r.packed_q8_scales=(lie_cuda_span){0};
    if(a->qkv.packed_joint_q8_columns) {
        if(a->qkv.packed_joint_q8_columns!=v.dimensions[1]||
           !a->qkv.packed_joint_q8_codes.data||
           !a->qkv.packed_joint_q8_scales.data)
            return invalid(e,"Joint GDN packed Q8 prefix differs from its typed view");
        v.packed_q8_codes=a->qkv.packed_joint_q8_codes;
        v.packed_q8_scales=a->qkv.packed_joint_q8_scales;
    }
    v.packed_joint_q8_codes=v.packed_joint_q8_scales=(lie_cuda_span){0};
    v.packed_joint_q8_columns=0u;
    r.packed_joint_q8_codes=r.packed_joint_q8_scales=(lie_cuda_span){0};
    r.packed_joint_q8_columns=0u;
    *out=v;*rates=r;return LIE_OK;
}
static lie_cuda_span slice(lie_cuda_span s,uint64_t offset,uint64_t bytes) {
    if(!s.data||offset>s.bytes||bytes>s.bytes-offset)return (lie_cuda_span){0};
    return (lie_cuda_span){(uint8_t *)s.data+offset,bytes};
}
static bool typed_prefill(const lie_cuda_qwen4exp_gdn_args *a) {
#ifdef LIE_SPARK_GDN_TYPED_PREFILL
    return a->rows==LIE_GDN_TYPED_PREFILL_ROWS && a->gdn.mode==LIE_GDN_PREFILL &&
        a->gdn.convention==LIE_GDN_GGUF_TILED && a->projection_fused==1u &&
        a->qkv.type==LIE_GGUF_Q8_0 && a->gate.type==LIE_GGUF_Q8_0 &&
        a->beta.type==LIE_GGUF_F32 && a->alpha.type==LIE_GGUF_F32;
#else
    (void)a;
    return false;
#endif
}
static lie_cuda_gdn_args core_args(const lie_cuda_qwen4exp_gdn_args *a) {
    lie_cuda_gdn_args g=a->gdn;
    g.abi_version=LIE_CUDA_GDN_ABI;g.struct_bytes=sizeof(g);
    g.rows=a->rows;g.nk=NK;g.nv=NV;g.stream=a->stream;
    g.buffers[LIE_GDN_PROJECTION]=typed_prefill(a)?a->projected:a->packed_projection;
    g.buffers[LIE_GDN_CONV_WEIGHT]=a->convolution.encoded;
    g.buffers[LIE_GDN_A_LOG]=a->a_log.encoded;
    g.buffers[LIE_GDN_DT_BIAS]=a->dt_bias.encoded;
    g.buffers[LIE_GDN_NORM]=a->norm.encoded;
    g.buffers[LIE_GDN_OUTPUT]=a->value_output;
    return g;
}
static lie_status check_projection(const lie_cuda_qwen4exp_gdn_args *a,
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t n,uint64_t offset,
    lie_error *e) {
    const uint64_t bytes=(uint64_t)a->rows*n*2u;
    lie_cuda_span output=slice(a->projected,offset,bytes);
    return lie_cuda_qwen4exp_dense_mm_validate(w,a->rows,a->input_stride,
        a->x,output,0,a->stream,e);
}

lie_status lie_cuda_qwen4exp_gdn_plan(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_gdn_sizes *out,lie_error *e) {
    if(!a||!out)return invalid(e,"Missing Qwen4Exp GDN plan input");
    if(a->abi_version!=LIE_CUDA_QWEN4EXP_GDN_ABI||a->struct_bytes!=sizeof(*a))
        return invalid_field(e,"ABI");
    if(a->projection_fused>1u)return invalid_field(e,"projection_fused");
    if(!a->rows||a->rows>262140u)return invalid_field(e,"rows");
    if(a->input_stride!=HIDDEN)return invalid_field(e,"input_stride");
    if(!a->stream)return invalid_field(e,"stream");
    if(a->gdn.mode>LIE_GDN_PREFILL)return invalid_field(e,"core.mode");
    if(!a->gdn.launch.sms||a->gdn.launch.device<0)
        return invalid_field(e,"core.launch");
    if(!shape(&a->qkv,2,HIDDEN,CHANNELS))return invalid_field(e,"qkv.shape");
    if(!shape(&a->gate,2,HIDDEN,VALUE))return invalid_field(e,"gate.shape");
    if(!shape(&a->beta,2,HIDDEN,NV))return invalid_field(e,"beta.shape");
    if(!shape(&a->alpha,2,HIDDEN,NV))return invalid_field(e,"alpha.shape");
    if(!shape(&a->convolution,2,4,CHANNELS))
        return invalid_field(e,"convolution.shape");
    if(!shape(&a->a_log,1,NV,0))return invalid_field(e,"a_log.shape");
    if(!shape(&a->dt_bias,1,NV,0))return invalid_field(e,"dt_bias.shape");
    if(!shape(&a->norm,1,HEAD,0))return invalid_field(e,"norm.shape");
    if(!shape(&a->output,2,VALUE,HIDDEN))return invalid_field(e,"output.shape");
    if(!dense(&a->qkv))return invalid_field(e,"qkv.type");
    if(!dense(&a->gate))return invalid_field(e,"gate.type");
    if(!dense(&a->beta))return invalid_field(e,"beta.type");
    if(!dense(&a->alpha))return invalid_field(e,"alpha.type");
    if(!dense(&a->output))return invalid_field(e,"output.type");
    if(a->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint,rates;
        lie_status s=joint_projection(a,&joint,&rates,e);if(s!=LIE_OK)return s;
    }
    if(a->convolution.type!=LIE_GGUF_BF16)
        return invalid_field(e,"convolution.type");
    if(a->a_log.type!=LIE_GGUF_F32)return invalid_field(e,"a_log.type");
    if(a->dt_bias.type!=LIE_GGUF_F32)return invalid_field(e,"dt_bias.type");
    if(a->norm.type!=LIE_GGUF_BF16)return invalid_field(e,"norm.type");
    if(a->gdn.rows!=a->rows)return invalid_field(e,"core.rows");
    if(a->gdn.nk!=NK)return invalid_field(e,"core.nk");
    if(a->gdn.nv!=NV)return invalid_field(e,"core.nv");
    if(a->gdn.stream!=a->stream)return invalid_field(e,"core.stream");
    if(!empty(a->gdn.buffers[LIE_GDN_PROJECTION]))
        return invalid_field(e,"core.projection");
    if(!empty(a->gdn.buffers[LIE_GDN_CONV_WEIGHT]))
        return invalid_field(e,"core.convolution_weight");
    if(!empty(a->gdn.buffers[LIE_GDN_A_LOG]))
        return invalid_field(e,"core.a_log");
    if(!empty(a->gdn.buffers[LIE_GDN_DT_BIAS]))
        return invalid_field(e,"core.dt_bias");
    if(!empty(a->gdn.buffers[LIE_GDN_NORM]))
        return invalid_field(e,"core.norm");
    if(!empty(a->gdn.buffers[LIE_GDN_OUTPUT]))
        return invalid_field(e,"core.output");
    uint64_t input_elements=(uint64_t)(a->rows-1u)*a->input_stride+HIDDEN;
    /* rows is capped above at 262140 and input_stride is fixed to HIDDEN, so
     * all element and byte extents below fit uint64_t and size_t. */
    lie_cuda_qwen4exp_gdn_sizes z={.projection_width=PROJECTION,
        .channels=CHANNELS,.value_width=VALUE,
        .input_bytes=input_elements*2u,
        .projected_bytes=(uint64_t)a->rows*PROJECTION*2u,
        .packed_projection_bytes=(uint64_t)a->rows*PROJECTION*2u,
        .value_output_bytes=(uint64_t)a->rows*VALUE*2u,
        .branch_output_bytes=(uint64_t)a->rows*HIDDEN*2u};
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gdn_validate(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_gdn_sizes *out,lie_error *e) {
    lie_cuda_qwen4exp_gdn_sizes z;
    lie_status s=lie_cuda_qwen4exp_gdn_plan(a,&z,e);if(s!=LIE_OK)return s;
    if(!present(a->x,z.input_bytes,2)||
       !present(a->projected,z.projected_bytes,16)||
       !present(a->packed_projection,z.packed_projection_bytes,16)||
       !present(a->value_output,z.value_output_bytes,16)||
       !present(a->branch_output,z.branch_output_bytes,16))
        return invalid(e,"Invalid Qwen4Exp GDN device buffer loan");

    const uint64_t qkv_bytes=(uint64_t)a->rows*CHANNELS*2u;
    const uint64_t gate_bytes=(uint64_t)a->rows*VALUE*2u;
    const uint64_t beta_bytes=(uint64_t)a->rows*NV*2u;
    s=check_projection(a,&a->qkv,CHANNELS,0,e);if(s!=LIE_OK)return s;
    s=check_projection(a,&a->gate,VALUE,qkv_bytes,e);if(s!=LIE_OK)return s;
    s=check_projection(a,&a->beta,NV,qkv_bytes+gate_bytes,e);if(s!=LIE_OK)return s;
    s=check_projection(a,&a->alpha,NV,qkv_bytes+gate_bytes+beta_bytes,e);if(s!=LIE_OK)return s;
    if(a->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint,rates;
        s=joint_projection(a,&joint,&rates,e);if(s!=LIE_OK)return s;
        lie_cuda_span target=rates.encoded.data?a->projected:a->packed_projection;
        s=lie_cuda_qwen4exp_dense_mm_validate(&joint,a->rows,a->input_stride,
            a->x,target,0,a->stream,e);if(s!=LIE_OK)return s;
        if(rates.encoded.data) {
            uint64_t offset=(uint64_t)a->rows*(CHANNELS+VALUE)*2u;
            s=lie_cuda_qwen4exp_dense_mm_validate(&rates,a->rows,a->input_stride,
                a->x,slice(a->projected,offset,(uint64_t)a->rows*2u*NV*2u),
                0,a->stream,e);if(s!=LIE_OK)return s;
        }
    }

    lie_cuda_gdn_args g=core_args(a);lie_cuda_gdn_sizes gz;
    uintptr_t status_ptr=(uintptr_t)a->status.data;
    if(!status_ptr||a->status.bytes!=sizeof(uint32_t)||
       status_ptr%_Alignof(uint32_t)||sizeof(uint32_t)>UINTPTR_MAX-status_ptr)
        return invalid(e,"Qwen4Exp recurrent layer requires an aligned sticky U32 status");
    s=lie_cuda_gdn_validate(&g,&gz,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_guard_validate(&g,a->status,e);if(s!=LIE_OK)return s;
    if(gz.projection_width!=PROJECTION||gz.channels!=CHANNELS)
        return invalid(e,"Qwen4Exp GDN core geometry differs from its projected row");

    /* The selected caller buffers and all GDN-owned state loans are mutually
     * disjoint; only core_args intentionally aliases GDN projection/output. */
    const lie_cuda_span own[]={a->x,a->projected,a->packed_projection,
        a->value_output,a->branch_output,a->q8_partials};
    const uint64_t own_bytes[]={z.input_bytes,z.projected_bytes,
        z.packed_projection_bytes,z.value_output_bytes,z.branch_output_bytes,
        a->q8_partials.bytes};
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<i;++j)
        if(overlap(own[i],own_bytes[i],own[j],own_bytes[j]))
            return invalid(e,"Qwen4Exp GDN input and workspaces overlap");
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        if(i==LIE_GDN_PROJECTION||i==LIE_GDN_OUTPUT)continue;
        if(overlap(a->projected,z.projected_bytes,g.buffers[i],gz.bytes[i])||
           overlap(a->packed_projection,z.packed_projection_bytes,g.buffers[i],gz.bytes[i])||
           overlap(a->branch_output,z.branch_output_bytes,g.buffers[i],gz.bytes[i])||
           overlap(a->x,z.input_bytes,g.buffers[i],gz.bytes[i])||
           overlap(a->q8_partials,a->q8_partials.bytes,g.buffers[i],gz.bytes[i]))
            return invalid(e,"Qwen4Exp GDN workspace overlaps recurrent state or scratch");
    }
    if(overlap(a->branch_output,z.branch_output_bytes,a->value_output,z.value_output_bytes)||
       overlap(a->branch_output,z.branch_output_bytes,a->packed_projection,z.packed_projection_bytes)||
       overlap(a->branch_output,z.branch_output_bytes,a->projected,z.projected_bytes))
        return invalid(e,"Qwen4Exp GDN output overlaps an intermediate");
    const lie_cuda_span status_operands[]={a->x,a->projected,a->packed_projection,
        a->value_output,a->branch_output,a->q8_partials};
    const uint64_t status_operand_bytes[]={z.input_bytes,z.projected_bytes,
        z.packed_projection_bytes,z.value_output_bytes,z.branch_output_bytes,
        a->q8_partials.bytes};
    for(unsigned i=0;i<6;++i)if(overlap(a->status,sizeof(uint32_t),
        status_operands[i],status_operand_bytes[i]))
        return invalid(e,"Qwen4Exp GDN status overlaps an input or output loan");
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->qkv,&a->gate,&a->beta,
        &a->alpha,&a->convolution,&a->a_log,&a->dt_bias,&a->norm,&a->output};
    const lie_cuda_span *mutable_spans[]={&a->projected,&a->packed_projection,
        &a->value_output,&a->branch_output,&a->q8_partials};
    const uint64_t mutable_bytes[]={z.projected_bytes,z.packed_projection_bytes,
        z.value_output_bytes,z.branch_output_bytes,a->q8_partials.bytes};
    for(unsigned i=0;i<9;++i)for(unsigned j=0;j<5;++j)
        if(overlap(weights[i]->encoded,weights[i]->encoded.bytes,
                   *mutable_spans[j],mutable_bytes[j]))
            return invalid(e,"Qwen4Exp GDN mutable loan overlaps a source weight");
    for(unsigned i=0;i<9;++i) {
        if(overlap(a->status,sizeof(uint32_t),weights[i]->encoded,
                   weights[i]->encoded.bytes))
            return invalid(e,"Qwen4Exp GDN status overlaps a source weight");
        if(overlap(a->x,z.input_bytes,weights[i]->encoded,weights[i]->encoded.bytes))
            return invalid(e,"Qwen4Exp GDN input overlaps a source weight");
        for(unsigned j=0;j<LIE_GDN_BUFFER_COUNT;++j) {
            const int expected_parameter=(i==4&&j==LIE_GDN_CONV_WEIGHT)||
                (i==5&&j==LIE_GDN_A_LOG)||(i==6&&j==LIE_GDN_DT_BIAS)||
                (i==7&&j==LIE_GDN_NORM);
            if(!expected_parameter&&overlap(weights[i]->encoded,weights[i]->encoded.bytes,
                                             g.buffers[j],gz.bytes[j]))
                return invalid(e,"Qwen4Exp GDN state or scratch overlaps a source weight");
        }
    }
    *out=z;return LIE_OK;
}

static lie_cuda_qwen4exp_gdn_args projection_descriptor(
    const lie_cuda_qwen4exp_gdn_projection_args *p) {
    return (lie_cuda_qwen4exp_gdn_args){.rows=p->rows,.input_stride=p->input_stride,
        .stream=p->stream,.qkv=p->qkv,.gate=p->gate,.beta=p->beta,.alpha=p->alpha,
        .x=p->x,.projected=p->projected,.packed_projection=p->packed_projection,
        .q8_partials=p->q8_partials,.projection_fused=p->projection_fused,
        .gdn={.mode=p->mode}};
}
lie_status lie_cuda_qwen4exp_gdn_projection_validate(
    const lie_cuda_qwen4exp_gdn_projection_args *p,lie_error *e) {
    if(!p||(uintptr_t)p%_Alignof(lie_cuda_qwen4exp_gdn_projection_args)||
       p->abi_version!=LIE_CUDA_QWEN4EXP_GDN_PROJECTION_ABI||p->struct_bytes!=sizeof(*p)||
       !p->rows||p->rows>262140u||p->input_stride!=HIDDEN||p->mode>LIE_CUDA_QMM_PREFILL||
       p->projection_fused>1u||!p->stream)
        return invalid(e,"Invalid native GDN cohort projection ABI or geometry");
    lie_cuda_qwen4exp_gdn_args a=projection_descriptor(p);
    const lie_cuda_qwen4exp_tensor_view *weights[]={&p->qkv,&p->gate,&p->beta,&p->alpha};
    const uint32_t columns[]={CHANNELS,VALUE,NV,NV};
    const uint64_t projected=(uint64_t)p->rows*PROJECTION*2u,input=(uint64_t)p->rows*HIDDEN*2u;
    if(!present(p->x,input,2u)||!present(p->projected,projected,16u)||
       !present(p->packed_projection,projected,16u)||
       ((p->q8_partials.data==NULL)!=(p->q8_partials.bytes==0u)))
        return invalid(e,"Invalid native GDN cohort projection buffers");
    const lie_cuda_span buffers[]={p->x,p->projected,p->packed_projection,p->q8_partials,
        {(void *)p,sizeof(*p)}};
    const uint64_t used[]={input,projected,projected,p->q8_partials.bytes,sizeof(*p)};
    for(unsigned i=0;i<5;++i)for(unsigned j=0;j<i;++j)
        if(overlap(buffers[i],used[i],buffers[j],used[j])) {
            if(e)snprintf(e->message,sizeof(e->message),"Native GDN projection buffers overlap (%u,%u)",i,j);
            return LIE_INVALID;
        }
    uint64_t offset=0;
    for(unsigned i=0;i<4;++i) {
        if(!shape(weights[i],2,HIDDEN,columns[i])||!dense(weights[i]))
            return invalid(e,"Invalid native GDN cohort projection weight");
        lie_status s=lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(weights[i],p->rows,
            HIDDEN,p->x,slice(p->projected,offset,(uint64_t)p->rows*columns[i]*2u),
            0,p->stream,p->q8_partials,p->mode,e);if(s!=LIE_OK)return s;
        for(unsigned j=0;j<5;++j)
            if(overlap(weights[i]->encoded,weights[i]->encoded.bytes,buffers[j],used[j]))
                return invalid(e,"Native GDN projection weight overlaps its buffers");
        for(unsigned j=0;j<i;++j)
            if(overlap(weights[i]->encoded,weights[i]->encoded.bytes,weights[j]->encoded,weights[j]->encoded.bytes))
                return invalid(e,"Native GDN projection weights overlap");
        offset+=(uint64_t)p->rows*columns[i]*2u;
    }
    if(p->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint,rates;
        lie_status s=joint_projection(&a,&joint,&rates,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&joint,p->rows,HIDDEN,
            p->x,rates.encoded.data?p->projected:p->packed_projection,0,p->stream,
            p->q8_partials,p->mode,e);if(s!=LIE_OK)return s;
        if(rates.encoded.data) {
            uint64_t at=(uint64_t)p->rows*(CHANNELS+VALUE)*2u;
            s=lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(&rates,p->rows,HIDDEN,
                p->x,slice(p->projected,at,(uint64_t)p->rows*2u*NV*2u),0,
                p->stream,p->q8_partials,p->mode,e);if(s!=LIE_OK)return s;
        }
    }
    return LIE_OK;
}
static lie_status projection_enqueue(const lie_cuda_qwen4exp_gdn_args *a,
    bool direct_planes,lie_error *e) {
    lie_status s;
    const uint64_t qkv_bytes=(uint64_t)a->rows*CHANNELS*2u;
    const uint64_t gate_bytes=(uint64_t)a->rows*VALUE*2u;
    const uint64_t beta_bytes=(uint64_t)a->rows*NV*2u;
    const lie_cuda_span qkv=slice(a->projected,0,qkv_bytes);
    const lie_cuda_span gate=slice(a->projected,qkv_bytes,gate_bytes);
    const lie_cuda_span beta=slice(a->projected,qkv_bytes+gate_bytes,beta_bytes);
    const lie_cuda_span alpha=slice(a->projected,qkv_bytes+gate_bytes+beta_bytes,beta_bytes);
    if(a->projection_fused) {
        lie_cuda_qwen4exp_tensor_view joint,rates;
        s=joint_projection(a,&joint,&rates,e);if(s!=LIE_OK)return s;
        lie_cuda_span target=rates.encoded.data?a->projected:a->packed_projection;
        s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&joint,a->rows,
            a->input_stride,a->x,target,0,a->stream,a->q8_partials,a->gdn.mode,e);
        if(s!=LIE_OK)return s;
        if(rates.encoded.data) {
            uint64_t offset=(uint64_t)a->rows*(CHANNELS+VALUE)*2u;
            s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&rates,a->rows,
                a->input_stride,a->x,slice(a->projected,offset,(uint64_t)a->rows*2u*NV*2u),
                0,a->stream,a->q8_partials,a->gdn.mode,e);if(s!=LIE_OK)return s;
            if(!direct_planes) {
                s=lie_cuda_qwen4exp_gdn_pack_typed_enqueue(a->rows,a->projected,
                    a->packed_projection,a->stream,e);if(s!=LIE_OK)return s;
            }
        }
    } else {
        s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->qkv,a->rows,
            a->input_stride,a->x,qkv,0,a->stream,a->q8_partials,a->gdn.mode,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->gate,a->rows,
            a->input_stride,a->x,gate,0,a->stream,a->q8_partials,a->gdn.mode,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->beta,a->rows,
            a->input_stride,a->x,beta,0,a->stream,a->q8_partials,a->gdn.mode,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->alpha,a->rows,
            a->input_stride,a->x,alpha,0,a->stream,a->q8_partials,a->gdn.mode,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_gdn_pack_enqueue(a->rows,a->projected,a->packed_projection,a->stream,e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_projection_enqueue(
    const lie_cuda_qwen4exp_gdn_projection_args *p,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_gdn_projection_validate(p,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_gdn_args a=projection_descriptor(p);
    return projection_enqueue(&a,false,e);
}

lie_status lie_cuda_qwen4exp_gdn_enqueue(const lie_cuda_qwen4exp_gdn_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_gdn_sizes z;
    lie_status s=lie_cuda_qwen4exp_gdn_validate(a,&z,e);if(s!=LIE_OK)return s;
    const bool direct_planes=typed_prefill(a);
    s=projection_enqueue(a,direct_planes,e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_args g=core_args(a);
#ifdef LIE_SPARK_GDN_TYPED_PREFILL
    s=direct_planes?lie_cuda_gdn_typed_prefill_enqueue(&g,a->status,e):
        lie_cuda_gdn_guard_enqueue(&g,a->status,e);
#else
    s=lie_cuda_gdn_guard_enqueue(&g,a->status,e);if(s!=LIE_OK)return s;
#endif
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->output,a->rows,VALUE,
        a->value_output,a->branch_output,0,a->stream,a->q8_partials,a->gdn.mode,e);
    if(s!=LIE_OK)return s;
    const uint64_t last_row_offset=(uint64_t)(a->rows-1u)*HIDDEN*2u;
    lie_cuda_span last_output=slice(a->branch_output,last_row_offset,HIDDEN*2u);
    int code=lie_cuda_qwen4exp_gdn_status_or_async(a->stream,
        g.buffers[LIE_GDN_STATE_OUT].data,g.buffers[LIE_GDN_STATE_OUT].bytes,
        g.buffers[LIE_GDN_CONV_OUT].data,g.buffers[LIE_GDN_CONV_OUT].bytes,
        last_output.data,last_output.bytes,a->status.data);
    if(code!=0) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Qwen4Exp GDN numerical-status launch failed (CUDA error %d)",code);
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gdn_status_reset_enqueue(void *stream,
    lie_cuda_span status,lie_error *e) {
    uintptr_t p=(uintptr_t)status.data;
    if(!stream||!p||status.bytes!=sizeof(uint32_t)||
       p%_Alignof(uint32_t)||sizeof(uint32_t)>UINTPTR_MAX-p)
        return invalid(e,"Invalid Qwen4Exp recurrent status reset span");
    int code=lie_cuda_qwen4exp_gdn_status_reset_async(stream,status.data);
    if(code!=0) {
        if(e)snprintf(e->message,sizeof(e->message),
            "Qwen4Exp GDN status reset failed (CUDA error %d)",code);
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
