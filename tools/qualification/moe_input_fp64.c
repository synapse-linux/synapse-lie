/* SPDX-License-Identifier: MIT */
#include "moe_input_fp64.h"
#include "qual_gpu_module.h"
#include <math.h>
extern const unsigned char lie_qual_moe_fp64_code[];
size_t lie_qual_moe_fp64_count(uint32_t rows,uint32_t hidden,uint32_t mid,uint32_t router){
    if(!rows||rows>16||!hidden||hidden>2560||hidden%32||!mid||mid>640||mid%32||!router||router>513)return 0;
    return (size_t)rows*(2*router+6*mid+5*hidden);
}
bool lie_qual_moe_fp64(const void *const in[7],uint32_t rows,uint32_t hidden,uint32_t mid,uint32_t router,double *out){
    size_t count=lie_qual_moe_fp64_count(rows,hidden,mid,router);
    if(!in||!out||!count)return false;
#ifdef LIE_QUAL_MOE_HOST_FIXTURE
    if(rows!=2||hidden!=32||mid!=32||router!=3)return false;
#endif
    size_t sizes[]={(size_t)router*hidden*4,(size_t)rows*hidden*4,
        (size_t)mid*(hidden/32)*34,(size_t)mid*(hidden/32)*34,(size_t)(hidden/32)*576,
        (size_t)rows*mid*2,(size_t)hidden*(mid/32)*34};
    for(unsigned a=0;a<7;++a){
        if(!in[a])return false;
        if(a<2){const float *v=in[a];for(size_t i=0;i<sizes[a]/4;++i)if(!isfinite(v[i]))return false;}
        else if(a==5){const uint16_t *v=in[a];for(size_t i=0;i<sizes[a]/2;++i)if((v[i]&0x7c00u)==0x7c00u)return false;}
        else if(a==4){for(unsigned b=0;b<hidden/32;++b)for(unsigned t=0;t<rows;++t){float scale;memcpy(&scale,(const char *)in[a]+b*576+512+t*4,4);if(!isfinite(scale)||scale<0)return false;}}
        else for(size_t b=0;b<sizes[a];b+=34){uint16_t v;memcpy(&v,(const char *)in[a]+b,2);if((v&0x7c00u)==0x7c00u)return false;}
    }
    qual_gpu owner={0};void *d[8]={0};bool ok=qg_open(&owner,lie_qual_moe_fp64_code);
    for(unsigned a=0;ok&&a<8;++a)ok=qg_buffer(&owner,a<7?sizes[a]:count*8,d+a);
    for(unsigned a=0;ok&&a<7;++a)ok=qg_upload(&owner,d[a],in[a],sizes[a]);
    void *up[]={d,d+1,d+2,d+3,d+4,d+5,d+6,d+7,&rows,&hidden,&mid,&router};
    void *down[]={d+5,d+6,d+7,&rows,&hidden,&mid,&router};
    if(ok)ok=qg_launch(&owner,"lie_qual_moe_up_fp64",rows*(router>mid?router:mid),up)&&
        qg_launch(&owner,"lie_qual_moe_down_fp64",rows*hidden,down)&&qg_read(&owner,out,d[7],count*8);
    if(ok)for(size_t i=0;i<count;++i)if(!isfinite(out[i]))ok=false;
    bool closed=qg_close(&owner);return ok&&closed;
}
bool lie_qual_moe_fp64_fixture(void){
    /* Explicit tiny synthetic known-answer check, not original operands. */
    float rw[96],x[64];signed char weights[1088],packed[576]={0};uint16_t native[64];double out[716];
    for(unsigned i=0;i<96;++i)rw[i]=1;
    for(unsigned i=0;i<64;++i){x[i]=.5f;native[i]=0x3c00;}
    for(unsigned b=0;b<32;++b){uint16_t h=0x3800;memcpy(weights+b*34,&h,2);memset(weights+b*34+2,1,32);}
    for(unsigned t=0;t<2;++t){float scale=1.0f/128;memcpy(packed+512+t*4,&scale,4);
        for(unsigned h=0;h<32;++h)packed[(h/16)*256+t*16+h%16]=64;}
    const void *in[]={rw,x,weights,weights,packed,native,weights};
    if(lie_qual_moe_fp64_count(2,32,32,3)!=716||!lie_qual_moe_fp64(in,2,32,32,3,out))return false;
    for(unsigned i=0;i<6;++i)if(fabs(out[i]-16)>1e-11||out[6+i]<=0)return false;
    for(unsigned i=0;i<64;++i){
        if(fabs(out[12+i]-8)>1e-11||fabs(out[76+i]-8)>1e-11||out[204+i]<=0)return false;
        for(unsigned offset=140;offset<=332;offset+=64)if(offset!=204&&fabs(out[offset+i]-64/(1+exp(-8)))>1e-11)return false;
        if(fabs(out[396+i]-16)>1e-11||out[460+i]<=0)return false;
        for(unsigned offset=524;offset<=652;offset+=64)if(fabs(out[offset+i]-1023.5)>1e-11)return false;
    }
    return true;
}
