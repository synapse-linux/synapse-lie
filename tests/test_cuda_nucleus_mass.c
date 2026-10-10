/* SPDX-License-Identifier: MIT */
/* Actual C17 composition over inert enqueue endpoints. HOST ONLY. */
#include "lie/cuda_nucleus_mass.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static lie_cuda_nucleus_mass_args expected;
static uint32_t calls,fail_at,report;
static uint64_t bits(double d) {uint64_t n;memcpy(&n,&d,8);return n;}
static int same(lie_cuda_span a,lie_cuda_span b) {return a.data==b.data && a.bytes==b.bytes;}
lie_status lie_cuda_pointwise_enqueue(const lie_cuda_pointwise_args *p,lie_error *e) {
    const uint32_t route[]={LIE_POINT_BF16_F32,LIE_POINT_F32_F64,LIE_POINT_DIV_F64_SCALAR,0,0,
        LIE_POINT_SUB_F64_ROW,LIE_POINT_EXP_F64,LIE_POINT_MUL_F64_SCALAR,LIE_POINT_FLOOR_F64,LIE_POINT_F64_I64};
    assert(calls<10 && calls!=3 && calls!=4 && p->op==route[calls]);
    const lie_cuda_span input[]={expected.logits,expected.cast_f32,expected.lane_a,{0},{0},
        expected.scaled,expected.lane_a,expected.lane_b,expected.lane_a,expected.lane_b};
    const lie_cuda_span output[]={expected.cast_f32,expected.lane_a,expected.scaled,{0},{0},
        expected.lane_a,expected.lane_b,expected.lane_a,expected.lane_b,expected.mass};
    assert(p->rows==expected.rows && p->columns==expected.columns && p->stream==expected.stream &&
        same(p->guard,expected.guard) && same(p->input,input[calls]) && same(p->output,output[calls]));
    if(calls==2)assert(bits(p->scalar)==bits(expected.temperature<1e-6?1e-6:expected.temperature));
    if(calls==7)assert(bits(p->scalar)==bits(0x1p40));
    if(calls==5)assert(same(p->other,expected.top));else assert(!p->other.data && !p->other.bytes);
    lie_cuda_pointwise_sizes z;assert(lie_cuda_pointwise_validate(p,&z,e)==LIE_OK);
    if(report)printf("[%u,%u,%u,%u,%llu]\n",0u,p->op,p->rows,p->columns,(unsigned long long)bits(p->scalar));
    ++calls;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_reduce_enqueue(const lie_cuda_reduce_args *r,lie_error *e) {
    assert((calls==3 || calls==4) && r->op==LIE_CUDA_REDUCE_MAX_F64 && r->rows==expected.rows &&
        r->columns==(calls==3?expected.columns:1u) && r->stream==expected.stream && same(r->guard,expected.guard) &&
        same(r->input,calls==3?expected.scaled:expected.row_top) && same(r->values,calls==3?expected.row_top:expected.top) &&
        same(r->indices,expected.indices));
    lie_cuda_reduce_sizes z;assert(lie_cuda_reduce_validate(r,&z,e)==LIE_OK);
    assert(same(r->scratch,z.scratch_bytes?expected.scratch:(lie_cuda_span){0}));
    if(report)printf("[%u,%u,%u,%u,%llu]\n",1u,r->op,r->rows,r->columns,0ull);
    ++calls;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_cuda_nucleus_mass_args args(uint32_t rows,uint32_t columns,double temperature,uint32_t aliases) {
    lie_cuda_nucleus_mass_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.columns=columns,
        .temperature=temperature,.device={48,2048},.stream=(void *)(uintptr_t)1};
    lie_cuda_reduce_sizes z,w;lie_error e={0};
    assert(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,columns,&a.device,&z,&e)==LIE_OK);
    assert(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_MAX_F64,rows,1,&a.device,&w,&e)==LIE_OK);
    uint64_t n=(uint64_t)rows*columns;
    lie_cuda_span *spans[]={&a.logits,&a.cast_f32,&a.lane_a,&a.lane_b,&a.scaled,&a.row_top,&a.top,&a.indices,&a.mass,&a.scratch,&a.guard};
    uint64_t bytes[]={n*2,n*4,n*8,n*8,n*8,(uint64_t)rows*8,(uint64_t)rows*8,(uint64_t)rows*8,n*8,
        z.scratch_bytes>w.scratch_bytes?z.scratch_bytes:w.scratch_bytes,4};
    for(uint32_t i=0;i<11;++i)if(bytes[i])*spans[i]=(lie_cuda_span){(void *)(uintptr_t)(UINT64_C(0x10000000000)*(i+1)),bytes[i]};
    if(aliases&1)a.cast_f32=a.lane_b;
    if(aliases&2)a.mass=a.lane_a;
    return a;
}
static void execute(lie_cuda_nucleus_mass_args a,int failures) {
    expected=a;lie_error e={0};lie_cuda_nucleus_mass_sizes z;
    assert(lie_cuda_nucleus_mass_validate(&a,&z,&e)==LIE_OK);
    calls=fail_at=0;assert(lie_cuda_nucleus_mass_enqueue(&a,&e)==LIE_OK && calls==10);
    if(failures)for(uint32_t f=1;f<=10;++f) {
        calls=0;fail_at=f;assert(lie_cuda_nucleus_mass_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==f);
    }
    fail_at=0;
}
static void refuse(lie_cuda_nucleus_mass_args a) {
    lie_error e={0};lie_cuda_nucleus_mass_sizes marker,z;memset(&marker,0xa5,sizeof(marker));z=marker;
    assert(lie_cuda_nucleus_mass_validate(&a,&z,&e)==LIE_INVALID && !memcmp(&marker,&z,sizeof(z)));
    calls=0;assert(lie_cuda_nucleus_mass_enqueue(&a,&e)==LIE_INVALID && !calls);
}
static void refusal_cases(void) {
    lie_cuda_nucleus_mass_args a=args(35,248320,0.7,0),bad=a;
    bad.abi_version=2;refuse(bad);bad=a;--bad.struct_bytes;refuse(bad);bad=a;bad.stream=NULL;refuse(bad);
    bad=a;bad.rows=0;refuse(bad);bad=a;bad.rows=65536;refuse(bad);bad=a;bad.columns=0;refuse(bad);
    bad=a;bad.columns=INT32_MAX;refuse(bad);bad=a;bad.device.multiprocessors=0;refuse(bad);
    const double invalid[]={0.0,-0.0,-1.0,INFINITY,-INFINITY,NAN};
    for(uint32_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i){bad=a;bad.temperature=invalid[i];refuse(bad);}
    for(uint32_t i=0;i<11;++i) {
        bad=a;lie_cuda_span *spans[]={&bad.logits,&bad.cast_f32,&bad.lane_a,&bad.lane_b,&bad.scaled,&bad.row_top,&bad.top,&bad.indices,&bad.mass,&bad.scratch,&bad.guard};
        if(spans[i]->bytes) {
            --spans[i]->bytes;refuse(bad);bad=a;spans[i]->data=NULL;refuse(bad);
            bad=a;spans[i]->data=(void *)((uintptr_t)spans[i]->data+1);refuse(bad);
        }
        for(uint32_t j=i+1;j<11;++j)if(spans[i]->bytes && spans[j]->bytes) {
            if(i==2 && j==8)continue; /* Exact allowed temporal binding. */
            bad=a;spans[j]->data=spans[i]->data;refuse(bad);
        }
    }
    bad=args(1,1,0.7,0);assert(!bad.scratch.bytes);bad.scratch=(lie_cuda_span){(void *)(uintptr_t)16,16};refuse(bad);
    bad=a;bad.cast_f32=a.lane_b;bad.cast_f32.bytes/=2;refuse(bad);
    bad=a;bad.mass=a.lane_a;bad.mass.bytes+=8;refuse(bad);
    /* Individually valid operations must not clobber retained scaled logits
     * through a later temporary, or put the immutable guard in dead scratch. */
    bad=a;bad.lane_b=a.scaled;refuse(bad);bad=a;bad.guard.data=a.row_top.data;refuse(bad);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--flow-json")) {
        const uint32_t rows[]={1,2,7,35,128,65535};const uint32_t columns[]={1,2,127,512,1025,79591,248320};
        const double temperatures[]={1e-9,1e-6,0.01,0.7,1.0,2.0};report=1;
        for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
        for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c)
        for(uint32_t t=0;t<sizeof(temperatures)/sizeof(temperatures[0]);++t) {
            if((uint64_t)rows[r]*columns[c]>((uint64_t)INT32_MAX+7)/8)continue;
            execute(args(rows[r],columns[c],temperatures[t],3),0);
        }
        return 0;
    }
    assert(argc==1);
    const uint32_t rows[]={1,2,35,128,65535},columns[]={1,2,127,1025,79591,248320};
    for(uint32_t r=0;r<sizeof(rows)/sizeof(rows[0]);++r)
    for(uint32_t c=0;c<sizeof(columns)/sizeof(columns[0]);++c) {
        if((uint64_t)rows[r]*columns[c]>((uint64_t)INT32_MAX+7)/8)continue;
        for(uint32_t aliases=0;aliases<4;++aliases)execute(args(rows[r],columns[c],1e-9,aliases),1);
    }
    refusal_cases();puts("Original nucleus mass C17 order, temporal loans, clamp and all submission frontiers PASS (HOST ONLY; NO CUDA ARITHMETIC)");
    return 0;
}
