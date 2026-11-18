/* SPDX-License-Identifier: MIT */
#include "hc_ffn_fp64.h"
#include "qual_gpu_module.h"
#include <math.h>
extern const unsigned char lie_qual_ffn_fp64_code[];
size_t lie_qual_ffn_fp64_count(uint32_t rows,uint32_t hidden,uint32_t rank){
    if(!rows||rows>16||!hidden||hidden>2560||hidden%32||!rank||rank>320)return 0;
    return (size_t)rows*(4*rank+6*hidden+24);
}
bool lie_qual_ffn_fp64(const void *const in[9],uint32_t rows,uint32_t hidden,uint32_t rank,double *out){
    size_t count=lie_qual_ffn_fp64_count(rows,hidden,rank);
    if(!in||!out||!count)return false;
#ifdef LIE_QUAL_FFN_HOST_FIXTURE
    if(rows!=2||hidden!=32||rank!=3)return false;
#endif
    size_t sizes[]={(size_t)rank*4*hidden*2,(size_t)rows*4*hidden*2,(size_t)rows*rank*4,
        (size_t)4*hidden*rank*2,(size_t)rows*rank*2,(size_t)rows*4*hidden*4,
        (size_t)4*4*hidden*4,(size_t)rows*hidden*4,(size_t)(hidden/32)*576};
    for(unsigned a=0;a<9;++a){
        if(!in[a])return false;
        if(a==0||a==1||a==3||a==4){
            const uint16_t *v=in[a];for(size_t i=0;i<sizes[a]/2;++i)if((v[i]&0x7c00u)==0x7c00u)return false;
        }else if(a!=8){
            const float *v=in[a];for(size_t i=0;i<sizes[a]/4;++i)if(!isfinite(v[i]))return false;
        }
    }
    qual_gpu owner={0};void *d[10]={0};bool ok=qg_open(&owner,lie_qual_ffn_fp64_code);
    for(unsigned a=0;ok&&a<10;++a)ok=qg_buffer(&owner,a<9?sizes[a]:count*8,d+a);
    for(unsigned a=0;ok&&a<9;++a)ok=qg_upload(&owner,d[a],in[a],sizes[a]);
    void *args[]={d,d+1,d+2,d+3,d+4,d+5,d+6,d+7,d+8,d+9,&rows,&hidden,&rank};
    unsigned work=rows*(hidden>rank?hidden:rank);
    if(ok)ok=qg_launch(&owner,"lie_qual_ffn_fp64",work,args)&&qg_read(&owner,out,d[9],count*8);
    if(ok)for(size_t i=0;i<count;++i)if(!isfinite(out[i]))ok=false;
    bool closed=qg_close(&owner);return ok&&closed;
}
bool lie_qual_ffn_fp64_fixture(void){
    /* Tiny explicit synthetic known-answer gate. No original model data. */
    uint16_t dw[384],dx[256],uw[384],low[6];float nd[6],xn[256],iw[512],mixed[64];
    signed char packed[576]={0};double out[456];
    for(unsigned i=0;i<384;++i)dw[i]=uw[i]=0x3c00;
    for(unsigned i=0;i<256;++i){dx[i]=0x3800;xn[i]=(float)((i%128)/32+1);}
    for(unsigned i=0;i<6;++i){low[i]=0x3800;nd[i]=(float)((int)(i%3)-1);}
    for(unsigned i=0;i<512;++i)iw[i]=.25f;
    for(unsigned i=0;i<64;++i)mixed[i]=1;
    float scale=1.0f/127.0f;
    for(unsigned t=0;t<2;++t){
        memcpy(packed+512+t*4,&scale,4);
        for(unsigned h=0;h<32;++h)packed[(h/16)*256+t*16+h%16]=127;
    }
    const void *in[]={dw,dx,nd,uw,low,xn,iw,mixed,packed};
    if(lie_qual_ffn_fp64_count(2,32,3)!=456||!lie_qual_ffn_fp64(in,2,32,3,out))return false;
    for(unsigned i=0;i<6;++i)if(fabs(out[i]-64)>1e-11||out[6+i]<=0||
        fabs(out[12+i]-(.25*nd[i]/(1+exp(-.25*nd[i]))))>1e-11||out[18+i]<=0)return false;
    for(unsigned i=0;i<64;++i)if(fabs(out[24+i]-2.5/(1+exp(-1.5)))>1e-11||out[88+i]<=0||
        fabs(out[200+i]-127*(double)scale)>1e-11||out[264+i]<=0||
        out[328+i]>out[392+i]||out[392+i]<=0)return false;
    for(unsigned i=0;i<24;++i)if(fabs(out[152+i]-(i%3?0:80))>1e-11||out[176+i]<=0)return false;
    return true;
}
