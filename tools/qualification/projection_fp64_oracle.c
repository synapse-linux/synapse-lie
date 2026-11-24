/* SPDX-License-Identifier: MIT */
#include "projection_fp64_oracle.h"
#include "qual_gpu_module.h"
#include <math.h>
/* Reuse the independently qualified R1185 code object, dot entry only. */
extern const unsigned char lie_qual_ssm_fp64_code[];
bool lie_qual_projection_fp64(const double *w,const double *x,uint32_t m,uint32_t k,double *y) {
    if(!w||!x||!y||!m||m>2560||!k||k>6144) return false;
#ifdef LIE_QUAL_PROJECTION_HOST_FIXTURE
    if(m!=3||k!=5) return false;
#endif
    for(size_t i=0;i<(size_t)m*k;++i) if(!isfinite(w[i])) return false;
    for(size_t i=0;i<4u*k;++i) if(!isfinite(x[i])) return false;
    qual_gpu o={0};void *dw=NULL,*dx=NULL,*dy=NULL;
    size_t wb=(size_t)m*k*8,xb=4u*k*8,yb=4u*m*8;
    bool ok=qg_open(&o,lie_qual_ssm_fp64_code)&&qg_buffer(&o,wb,&dw)&&
        qg_buffer(&o,xb,&dx)&&qg_buffer(&o,yb,&dy)&&
        qg_upload(&o,dw,w,wb)&&qg_upload(&o,dx,x,xb);
    void *args[]={&dw,&dx,&dy,&m,&k};
    if(ok) ok=qg_launch(&o,"lie_qual_ssm_dot_fp64",4*m,args)&&qg_read(&o,y,dy,yb);
    if(ok) for(size_t i=0;i<4u*m;++i) if(!isfinite(y[i])) ok=false;
    bool closed=qg_close(&o);
    return ok&&closed;
}
bool lie_qual_projection_fp64_fixture(void) {
    /* Synthetic asymmetric matrices, including zero and sign changes. */
    const double w[]={1,2,4,8,16,-2,3,5,7,11,.5,-1,2,-4,8};
    const double x[]={1,-2,3,-4,5,2,1,-3,.5,-1,0,0,0,0,0,-1,4,-2,3,.5};
    const double want[]={57,34,64.5,-20,-23.5,-16,0,0,0,31,30.5,-16.5};
    double y[12];
    return lie_qual_projection_fp64(w,x,3,5,y)&&!memcmp(y,want,sizeof want);
}
