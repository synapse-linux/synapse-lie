/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vector.h"
#include "lie/qwen_q8_fixed6144.h"
#include <limits.h>
static bool multiply(size_t a,size_t b,size_t *out) {
    if(b&&a>SIZE_MAX/b)return false;
    *out=a*b;return true;
}
bool lie_qwen_q8_1_plan_make(const lie_qwen_q8_1_view *v,lie_qwen_q8_1_plan *out) {
    if(!v||!out||!v->columns||v->columns>INT64_MAX||v->padded_columns<v->columns||
       v->padded_columns>INT64_MAX||v->padded_columns%32||!v->rows||!v->planes||!v->groups||
       v->stride_row>INT64_MAX||v->stride_plane>INT64_MAX||v->stride_group>INT64_MAX)return false;
    uint64_t span=v->columns;
    const uint64_t strides[]={v->stride_row,v->stride_plane,v->stride_group};
    const uint32_t extents[]={v->rows,v->planes,v->groups};
    for(unsigned i=0;i<3;++i){
        uint64_t count=extents[i]-1;
        if(count&&strides[i]>(INT64_MAX-span)/count)return false;
        span+=count*strides[i];
    }
    if(v->planes>INT_MAX)return false; /* Original reached plane counts are signed token counts. */
    const uint64_t gx=(v->padded_columns+255)/256,gz=(uint64_t)v->planes*v->groups;
    if(gx>UINT32_MAX||gz>UINT32_MAX)return false;
    size_t elements,bytes;
    if(v->padded_columns>SIZE_MAX||!multiply((size_t)v->padded_columns,v->rows,&elements)||
       !multiply(elements,v->planes,&elements)||!multiply(elements,v->groups,&elements)||
       elements>INT64_MAX||!multiply(elements/32,36,&bytes))return false;
    /* Same exact integer fast-division preparation as the original host helper. */
    uint32_t d=v->planes,L=0;
    while(L<32&&(UINT32_C(1)<<L)<d)++L;
    uint32_t mp=(uint32_t)((UINT64_C(1)<<32)*((UINT64_C(1)<<L)-d)/d+1);
    lie_qwen_q8_1_plan p={.view=*v,.bytes=bytes,.grid_x=(uint32_t)gx,.grid_y=v->rows,
      .grid_z=(uint32_t)gz,.threads=256,.fastdiv={mp,L,d}};
    *out=p;return true;
}
bool lie_qwen_q8_1_contiguous(size_t rows,size_t k,lie_qwen_q8_1_plan *out) {
    if(!rows||rows>INT_MAX||!k||k>INT_MAX||k%32)return false;
    lie_qwen_q8_1_view v={.columns=k,.padded_columns=(k+511)/512*512,
      .stride_row=k,.stride_plane=(uint64_t)k*rows,.stride_group=(uint64_t)k*rows,.rows=(uint32_t)rows,.planes=1,.groups=1};
    return lie_qwen_q8_1_plan_make(&v,out);
}
static bool vector_plan(size_t n,size_t m,size_t k,bool gated,bool cache,lie_qwen_vector_plan *out) {
    const bool wide=k==2560&&m>=8192&&n<=48;
    const bool matrix_shape=cache?((k==2560&&m>=1024)||(k==320&&m==10240)):(k==2560&&m>=2560);
    const bool grouped=cache&&matrix_shape&&n>48&&n%32==0;
    if(!out||!n||!m||!k||n>INT_MAX||m>INT_MAX||k>INT_MAX||k%32||
      n>INT_MAX/m||m>INT_MAX/(k/32)||(n>32&&!wide&&!grouped&&(m!=320||k!=10240||n%8))||(n>8&&gated))return false;
    lie_qwen_vector_plan p={.route=LIE_QWEN_VECTOR_SINGLE,.specialization=(uint32_t)n,
      .grid_x=(uint32_t)m,.grid_y=1,.threads=32,.input_stride=(uint32_t)(((k+511)/512*512)/32),.gated=gated};
    if(n<=8&&m==320&&k==10240&&!gated)p.route=LIE_QWEN_VECTOR_HC;
    else if(n>8&&n%8==0&&m==320&&k==10240){p.route=LIE_QWEN_VECTOR_HC_GROUPED;p.specialization=8;p.grid_y=(uint32_t)(n/8);}
    else if(!gated&&grouped){p.route=LIE_QWEN_VECTOR_MATRIX_GROUPED;p.specialization=2;p.grid_x=(uint32_t)((m+15)/16);p.grid_y=(uint32_t)(n/32);p.threads=256;}
    else if(!gated&&matrix_shape&&n>=9&&n<=48){p.route=LIE_QWEN_VECTOR_MATRIX;p.specialization=(uint32_t)((n+15)/16);p.ragged=n%16!=0;p.grid_x=(uint32_t)((m+15)/16);p.threads=256;}
    else if(n>8){p.route=LIE_QWEN_VECTOR_BATCH;p.specialization=(uint32_t)((n+7)/8);p.ragged=n%8!=0;p.threads=32*p.specialization;}
    *out=p;return true;
}
bool lie_qwen_vector_plan_make(size_t n,size_t m,size_t k,bool gated,lie_qwen_vector_plan *out) {
    return vector_plan(n,m,k,gated,false,out);
}
bool lie_qwen_vector_target_output_plan_make(const lie_qwen_dense_request *r,
    lie_qwen_vector_plan *out) {
    if(!r||!out||r->prefill||r->storage_type!=LIE_GGUF_Q8_0||
       r->k!=6144||r->m!=2560||r->rows<=LIE_QWEN_VEC_BATCH||r->rows>16)
        return false;
    lie_qwen_vector_plan p;
    if(!lie_qwen_vector_plan_make(r->rows,r->m,r->k,false,&p))return false;
    /* One 16-column tile. The matrix leaf preserves the vector K8 partial
     * sums and reduction order, suppressing stores beyond the final row. */
    p.route=LIE_QWEN_VECTOR_MATRIX;
    p.specialization=1;
    p.grid_x=r->m/16;
    p.threads=256;
    p.ragged=r->rows<16;
    *out=p;
    return true;
}
bool lie_qwen_vector_cache_plan_make(size_t n,size_t m,size_t k,bool gated,lie_qwen_vector_plan *out) {
    return vector_plan(n,m,k,gated,true,out);
}

/* Gufo a38917ab native decode leaves, opt-in after the common capacity checks. */
bool lie_qwen_vector_native_plan_make(size_t n,size_t m,size_t k,bool gated,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!out||!vector_plan(n,m,k,gated,true,&p))return false;
    if(p.route==LIE_QWEN_VECTOR_SINGLE){
        if(n>1)p.route=LIE_QWEN_VECTOR_SCATTER;
        else if(!gated&&m<=64&&k%(32*8*20)==0)p.route=LIE_QWEN_VECTOR_AHEAD;
    }
    *out=p;return true;
}

/* Shared shape eligibility; variant performance admission is separate. */
static bool ar_q8_input(const lie_qwen_dense_request *r) {
    return r&&!r->prefill&&r->storage_type==LIE_GGUF_Q8_0&&r->rows==1&&
        r->k==2560&&(r->m==16384||r->m==13312);
}
bool lie_qwen_vector_row_waves_plan_make(const lie_qwen_dense_request *r,
    uint32_t waves,lie_qwen_vector_plan *out) {
    if(!out||!ar_q8_input(r)||(waves!=4&&waves!=8))return false;
    lie_qwen_vector_plan p;
    if(!lie_qwen_vector_native_plan_make(r->rows,r->m,r->k,false,&p))return false;
    p.route=LIE_QWEN_VECTOR_ROW_WAVES;p.specialization=waves;
    p.grid_x=(r->m+waves-1)/waves;p.threads=32*waves;
    *out=p;return true;
}
bool lie_qwen_vector_lookahead_plan_make(const lie_qwen_dense_request *r,
    uint32_t steps,lie_qwen_vector_plan *out) {
    if(!out||!ar_q8_input(r)||(steps!=2&&steps!=10))return false;
    lie_qwen_vector_plan p;
    if(!lie_qwen_vector_native_plan_make(r->rows,r->m,r->k,false,&p))return false;
    /* K2560 has ten groups per lane, divisible by both admitted depths. */
    p.route=LIE_QWEN_VECTOR_LOOKAHEAD;p.specialization=steps;
    *out=p;return true;
}

bool lie_qwen_vector_shared_input_plan_make(const lie_qwen_dense_request *r,
    bool shared,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!out||!lie_qwen_vector_row_waves_plan_make(r,8,&p))return false;
    if(shared)p.route=LIE_QWEN_VECTOR_SHARED_INPUT;
    *out=p;return true;
}

bool lie_qwen_vector_register_rows_plan_make(const lie_qwen_dense_request *r,
    uint32_t output_rows,lie_qwen_vector_plan *out) {
    if(!out||!ar_q8_input(r)||(output_rows!=2&&output_rows!=4))return false;
    lie_qwen_vector_plan p;
    if(!lie_qwen_vector_native_plan_make(r->rows,r->m,r->k,false,&p))return false;
    p.route=LIE_QWEN_VECTOR_REGISTER_ROWS;p.specialization=output_rows;
    p.grid_x=r->m/output_rows;p.threads=32;
    *out=p;return true;
}

bool lie_qwen_vector_k_cooperative_plan_make(const lie_qwen_dense_request *r,
    lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!out||!ar_q8_input(r)||
       !lie_qwen_vector_native_plan_make(r->rows,r->m,r->k,false,&p))return false;
    p.route=LIE_QWEN_VECTOR_K_COOPERATIVE;p.specialization=2;p.threads=64;
    *out=p;return true;
}
bool lie_qwen_vector_k_cooperative_eligible(const lie_qwen_dense_request *r,
    bool ordinary_decode) {
    return ordinary_decode&&ar_q8_input(r);
}

bool lie_qwen_q8_fixed6144_plan_make(const lie_qwen_dense_request *r,
    bool ordinary_decode, lie_qwen_vector_plan *out) {
    if(!out||!ordinary_decode||!r||r->prefill||r->rows!=1||
       r->storage_type!=LIE_GGUF_Q8_0||r->k!=6144||r->m!=2560)return false;
    return lie_qwen_vector_native_plan_make(r->rows,r->m,r->k,false,out);
}
static bool fixed6144_span(const void *pointer,size_t bytes,unsigned alignment) {
    return pointer&&bytes&&(uintptr_t)pointer%alignment==0&&
        (uintptr_t)pointer<=UINTPTR_MAX-bytes;
}
static bool fixed6144_disjoint(const void *a,size_t an,const void *b,size_t bn) {
    return (uintptr_t)a+an<=(uintptr_t)b||(uintptr_t)b+bn<=(uintptr_t)a;
}
bool lie_qwen_q8_fixed6144_bind(const lie_qwen_q8_fixed6144_binding *b,
    const lie_qwen_dense_request *r,bool ordinary_decode,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!b||!out||!lie_qwen_q8_fixed6144_plan_make(r,ordinary_decode,&p)||
       b->weight_bytes<(size_t)2560*192*34||b->input_bytes<192*36||
       b->output_bytes<2560*sizeof(float)||
       !fixed6144_span(b->weights,b->weight_bytes,2)||
       !fixed6144_span(b->input,b->input_bytes,4)||
       !fixed6144_span(b->output,b->output_bytes,4)||
       !fixed6144_disjoint(b->weights,b->weight_bytes,b->input,b->input_bytes)||
       !fixed6144_disjoint(b->weights,b->weight_bytes,b->output,b->output_bytes)||
       !fixed6144_disjoint(b->input,b->input_bytes,b->output,b->output_bytes))return false;
    *out=p;return true;
}
