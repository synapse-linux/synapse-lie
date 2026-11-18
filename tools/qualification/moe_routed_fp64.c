/* SPDX-License-Identifier: MIT */
#include "moe_routed_fp64.h"
#include "qual_gpu_module.h"
#include <math.h>
#include <stdlib.h>
extern const unsigned char lie_qual_mr_fp64_code[];
size_t lie_qual_mr_fp64_count(unsigned rows,unsigned used,unsigned hidden,unsigned mid){
    if(!rows||rows>4||!used||used>10||!hidden||hidden>2560||hidden%256||!mid||mid>640||mid%32)return 0;
    return (size_t)rows*used*(4+6*mid+3*hidden)+2*rows*hidden;
}
bool lie_qual_mr_fp64(const void *const in[12],unsigned rows,unsigned used,unsigned hidden,unsigned mid,double *out){
    size_t count=lie_qual_mr_fp64_count(rows,used,hidden,mid),slots=(size_t)rows*used;
    if(!count||!in||!out)return false;
#ifdef LIE_QUAL_MR_HOST_FIXTURE
    if(rows!=2||used!=2||hidden!=256||mid!=32)return false;
#endif
    size_t sizes[]={slots*mid*(hidden/256)*66,slots*mid*(hidden/256)*66,(size_t)rows*hidden*2,
        slots*mid*4,slots*mid*2,slots*4,slots*hidden*((mid+255)/256)*84,
        slots*hidden*2,slots*4,(size_t)rows*hidden*4,rows*4,(size_t)rows*513*4};
    for(unsigned i=0;i<12;++i){
        if(!in[i])return false;
        if(i==2||i==4||i==7){const uint16_t *v=in[i];for(size_t k=0;k<sizes[i]/2;++k)if((v[k]&0x7c00)==0x7c00)return false;}
        else if(i==0||i==1||i==6){unsigned stride=i==6?84:66,off=i==6?80:0;
            for(size_t k=0;k<sizes[i];k+=stride)for(unsigned j=0;j<(i==6?2u:1u);++j){uint16_t v;memcpy(&v,(const char *)in[i]+k+off+j*2,2);if((v&0x7c00)==0x7c00)return false;}}
        else{const float *v=in[i];for(size_t k=0;k<sizes[i]/4;++k)if(!isfinite(v[k])||(i==5&&v[k]<=0))return false;}
    }
    qual_gpu o={0};void *d[13]={0};bool ok=qg_open(&o,lie_qual_mr_fp64_code);
    for(unsigned i=0;ok&&i<13;++i)ok=qg_buffer(&o,i<12?sizes[i]:count*8,d+i);
    for(unsigned i=0;ok&&i<12;++i)ok=qg_upload(&o,d[i],in[i],sizes[i]);
    void *top[]={d+11,d+12,&rows,&used};
    void *pair[]={d,d+1,d+2,d+3,d+12,&rows,&used,&hidden,&mid};
    void *down[]={d+6,d+4,d+5,d+12,&rows,&used,&hidden,&mid};
    void *final[]={d+7,d+8,d+9,d+10,d+12,&rows,&used,&hidden,&mid};
    if(ok)ok=qg_launch(&o,"lie_qual_mr_top_fp64",rows,top)&&
        qg_launch(&o,"lie_qual_mr_pair_fp64",slots*mid,pair)&&
        qg_launch(&o,"lie_qual_mr_down_fp64",slots*hidden,down)&&
        qg_launch(&o,"lie_qual_mr_final_fp64",rows*hidden,final)&&qg_read(&o,out,d[12],count*8);
    if(ok)for(size_t i=0;i<count;++i)if(!isfinite(out[i]))ok=false;
    bool closed=qg_close(&o);return ok&&closed;
}
static bool fixture_case(bool varied){
    unsigned char gw[8448]={0},dw[86016]={0};uint16_t x[512],scaled[128],expert[1024];
    float pair[128],inverse[4],weights[4],shared[512],gate[2]={0},logits[1026]={0};double out[4880];
    for(unsigned i=0;i<8448;i+=66){uint16_t h=0x3c00;memcpy(gw+i,&h,2);}
    for(unsigned i=0;i<86016;i+=84){memset(dw+i,1,16);memset(dw+i+16,0x55,64);uint16_t h=0x3c00;memcpy(dw+i+80,&h,2);}
    for(unsigned i=0;i<512;++i){x[i]=0x3400;shared[i]=.5f;}
    for(unsigned i=0;i<128;++i){pair[i]=1;scaled[i]=0x3800;}
    for(unsigned i=0;i<1024;++i)expert[i]=0x5000;
    for(unsigned i=0;i<4;++i){inverse[i]=2;weights[i]=(i&1)?0.75f:0.25f;}
    for(unsigned t=0;t<2;++t){logits[t*513]=2;logits[t*513+1]=1;}
    if(varied){
        for(unsigned at=0;at<8448;at+=66)for(unsigned group=0;group<8;++group){uint32_t hdr=0x1fffffff;memcpy(gw+at+6+group*8,&hdr,4);}
        for(unsigned at=0;at<86016;at+=84){memset(dw+at,0x21,16);memset(dw+at+16,0,64);uint16_t h=0x3800;memcpy(dw+at+82,&h,2);}
        for(unsigned i=0;i<1024;++i)expert[i]=0xd000;
        logits[1]=logits[514]=2;
    }
    const void *in[]={gw,gw,x,pair,scaled,inverse,dw,expert,weights,shared,gate,logits};
    if(lie_qual_mr_fp64_count(2,2,256,32)!=4880||!lie_qual_mr_fp64(in,2,2,256,32,out))return false;
    for(unsigned i=0;i<4;++i){double w=varied?.5:(i&1)?1/(1+exp(1)):1/(1+exp(-1));if(out[i]!=(i&1)||fabs(out[4+i]-w)>1e-12||out[8+i]<=0)return false;}
    for(unsigned i=0;i<128;++i){if(out[12+i]!=(varied?-192:64)||out[140+i]!=(varied?-192:64)||fabs(out[268+i]-(varied?36864/(1+exp(192)):4096/(1+exp(-64))))>(varied?1e-90:1e-9)||out[396+i]<=0||fabs(out[524+i]-out[268+i])>1e-9||out[652+i]!=8192)return false;}
    for(unsigned i=0;i<4;++i)if(out[780+i]!=0x1p-13)return false;
    for(unsigned i=0;i<1024;++i)if(out[784+i]!=(varied?-32:32)||out[1808+i]<=0||out[2832+i]!=(varied?-32:32))return false;
    for(unsigned i=0;i<512;++i)if(out[3856+i]!=(varied?-31.75:32.25)||out[4368+i]<=0)return false;
    return true;
}

bool lie_qual_mr_fp64_fixture(void){return fixture_case(false)&&fixture_case(true);}
