/* SPDX-License-Identifier: MIT */
#include "hc_combine_fp64.h"
#include "qual_gpu_module.h"
#include <math.h>
extern const unsigned char lie_qual_hc_fp64_code[];
bool lie_qual_hc_fp64(const float *before,const float *block,const float *inject,
 const float *gamma,const float *after,uint32_t rows,uint32_t hidden,uint32_t streams,
 uint32_t parts,double eps,double *residual,double *normal,double *bound){
    if(!before||!block||!inject||!gamma||!after||!residual||!normal||!bound||
        !rows||rows>4||!hidden||hidden>2560||!streams||streams>4||parts!=3||
        !isfinite(eps)||eps<=0)return false;
#ifdef LIE_QUAL_HC_HOST_FIXTURE
    if(rows!=2||hidden!=3||streams!=2)return false;
#endif
    size_t count=(size_t)rows*streams*hidden;
    const void *in[]={before,block,inject,gamma,after};
    size_t sizes[]={count*4,(size_t)rows*hidden*4,(size_t)rows*streams*parts*4,
        (size_t)streams*hidden*4,count*4};
    for(unsigned a=0;a<5;++a)for(size_t j=0;j<sizes[a]/4;++j)
        if(!isfinite(((const float *)in[a])[j]))return false;
    qual_gpu o={0};void *d[8]={0};bool ok=qg_open(&o,lie_qual_hc_fp64_code);
    for(unsigned a=0;ok&&a<8;++a)ok=qg_buffer(&o,a<5?sizes[a]:count*8,d+a);
    for(unsigned a=0;ok&&a<5;++a)ok=qg_upload(&o,d[a],in[a],sizes[a]);
    void *args[]={d,d+1,d+2,d+3,d+4,d+5,d+6,d+7,&rows,&hidden,&streams,&parts,&eps};
    if(ok)ok=qg_launch(&o,"lie_qual_hc_combine_fp64",rows*streams,args)&&
        qg_read(&o,residual,d[5],count*8)&&qg_read(&o,normal,d[6],count*8)&&
        qg_read(&o,bound,d[7],count*8);
    if(ok)for(size_t i=0;i<count;++i)
        if(!isfinite(residual[i])||!isfinite(normal[i])||!isfinite(bound[i])||bound[i]<=0)ok=false;
    bool closed=qg_close(&o);return ok&&closed;
}
bool lie_qual_hc_fp64_fixture(void){
    /* Tiny synthetic HOST expected values only; never model operands. */
    const float before[]={1,-2,3,4,-5,6,-7,8,9,-10,11,12};
    const float block[]={.25f,-.5f,2,-1,2,-3};
    const float inject[]={0,0,0,1.0f,1.0f,.1972246f,-1,-1,-.1972246f,0,0,0};
    const float gamma[]={1,2,-1,.5f,-2,3};
    const float after[]={0,0,0,1,-2,3,-4,5,-6,7,8,-9};
    double r[12],n[12],b[12];
    if(!lie_qual_hc_fp64(before,block,inject,gamma,after,2,3,2,3,(double)1e-6f,r,n,b))return false;
    for(unsigned id=0;id<4;++id){
        double logit=(double)inject[id*3]+(double)inject[id*3+1]+(double)inject[id*3+2];
        double weight=2/(1+exp(-logit/2)),squares=0;
        for(unsigned j=0;j<3;++j){double v=after[id*3+j];squares+=v*v;}
        double scale=1/sqrt(squares/3+(double)1e-6f);
        for(unsigned j=0;j<3;++j){
            unsigned i=id*3+j;
            double er=before[i]+block[(id/2)*3+j]*weight;
            double en=after[i]*scale*gamma[(id%2)*3+j];
            if(fabs(r[i]-er)>1e-11||fabs(n[i]-en)>1e-11||b[i]<=0)return false;
        }
    }
    return true;
}
