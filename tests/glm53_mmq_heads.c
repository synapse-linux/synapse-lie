/* SPDX-License-Identifier: MIT */
/* C17 byte/stride bounds only. No quantization, weight reads, model forward,
 * GPU execution or numerical acceptance. Check the selected kernels' index
 * formulas against independent token/head/column flattening and ownership. */
#include "../src/models/glm53/qwen_mmq_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned checks;
#define CHECK(x) do{++checks;if(!(x)){fprintf(stderr,"Head layout check failed at %d\n",__LINE__);exit(1);}}while(0)
static void addresses(uint32_t k,uint32_t m,uint32_t h,uint32_t t) {
    lie_glm53_mmq_heads_plan p;lie_error e={{0}};
    CHECK(lie_glm53_mmq_heads_make(8,k,m,h,t,0,&p,&e)==LIE_OK);
    /* A packed block contains128 int8 values and16 scale bytes. The copied
     * quantizer stores K planes of T blocks inside each channel. For K256,
     * gridDim.y=1 still contributes four planes; an unpadded stride overlaps. */
    const size_t nblocks=(size_t)h*t*(p.padded_columns/128);
    unsigned char *seen=calloc(nblocks,1);CHECK(seen);
    for(uint32_t head=0;head<h;++head)for(uint32_t col=0;col<p.padded_columns;col+=128)
        for(uint32_t token=0;token<t;++token) {
            size_t kernel=(size_t)head*p.packed_head_words/36+(col/128)*t+token;
            size_t independent=((size_t)head*(p.padded_columns/128)+col/128)*t+token;
            CHECK(kernel==independent && kernel<nblocks && !seen[kernel]);seen[kernel]=1;
            CHECK(kernel*144+144<=p.packed_bytes-80u*144u);
            if(col<k) {
                size_t src=(size_t)token*p.input_token_floats+head*p.input_head_floats+col;
                CHECK(src==((size_t)token*h+head)*k+col);
                CHECK(!(src%4) && (src+128)*4<=p.input_bytes);
            }
        }
    for(size_t i=0;i<nblocks;++i)CHECK(seen[i]==1);
    free(seen);
    /* Direct MMQ channel+column write-back must visit [T,H,M] exactly once,
     * including row and token tile tails. This is address bookkeeping only. */
    size_t nout=(size_t)t*h*m;
    seen=calloc(nout,1);CHECK(seen);
    for(uint32_t head=0;head<h;++head)for(uint32_t token=0;token<t;++token)
        for(uint32_t row=0;row<m;++row) {
            size_t kernel=(size_t)head*p.output_head_floats+(size_t)token*p.output_token_floats+row;
            size_t independent=((size_t)token*h+head)*m+row;
            CHECK(kernel==independent && kernel<nout && !seen[kernel]);seen[kernel]=1;
            CHECK((kernel+1)*4<=p.output_bytes);
            size_t weight=(size_t)head*p.weight_head_blocks+row*p.weight_row_blocks;
            CHECK(weight==((size_t)head*m+row)*(k/32));
            CHECK((weight+k/32)*34<=p.weight_bytes);
        }
    for(size_t i=0;i<nout;++i)CHECK(seen[i]==1);
    free(seen);
}
int main(void) {
    lie_error e={{0}};lie_glm53_mmq_heads_plan p,prior;
    const uint32_t ts[]={1,3,16,17,31,32,33,64,65,79,80,81,255,256,257,2048};
    const uint32_t hs[]={1,3,64};
    for(unsigned i=0;i<sizeof(ts)/sizeof(ts[0]);++i)for(unsigned j=0;j<3;++j)
        for(unsigned v=0;v<2;++v) {
            uint32_t k=v?512:256,m=v?256:512,t=ts[i],h=hs[j];
            CHECK(lie_glm53_mmq_heads_make(8,k,m,h,t,0,&p,&e)==LIE_OK);
            CHECK(p.input_bytes==(size_t)t*h*k*4 && p.output_bytes==(size_t)t*h*m*4);
            CHECK(p.weight_bytes==(size_t)h*m*(k/32)*34);
            CHECK(p.padded_columns==512 && p.packed_head_words==t*144u);
            CHECK(p.packed_bytes==(size_t)h*t*4*144+80u*144u);
            CHECK(!(p.scratch_bytes%256) && p.scratch_bytes>=p.packed_bytes);
            CHECK(p.scratch_bytes-p.packed_bytes<256);
            CHECK(p.input_head_floats==k && p.output_head_floats==m &&
                p.input_token_floats==h*k && p.output_token_floats==h*m);
            CHECK(p.weight_row_blocks==k/32 && p.weight_head_blocks==m*(k/32));
            CHECK(p.tile_columns==(t<=16?16u:t<=32?32u:t<=64?64u:80u));
            lie_glm53_mmq_plan moe;
            CHECK(lie_glm53_mmq_plan_make(16,4096,2048,t,288,8,0,0,&moe,&e)==LIE_OK);
            CHECK(p.packed_bytes<=moe.packed_bytes);
        }
    const uint32_t tiles[]={16,32,64,80};
    for(unsigned i=0;i<4;++i) {
        CHECK(lie_glm53_mmq_heads_make(8,256,65,3,17,tiles[i],&p,&e)==LIE_OK);
        CHECK(p.tile_columns==tiles[i]);
    }
    addresses(256,65,3,17);addresses(512,7,64,1);
    addresses(512,256,3,33);addresses(256,512,3,3);
    /* Larger padded K and non-power-of-two heads are valid address geometry,
     * not a claim of another model's supported graph. */
    addresses(768,9,3,3);
    addresses(256,65,3,4096);
    memset(&p,0x5a,sizeof(p));prior=p;
    const uint32_t invalid[][6]={
        {8,0,512,64,1,0},{8,128,512,64,1,0},{8,16385,512,64,1,0},
        {8,256,0,64,1,0},{8,256,154881,64,1,0},{8,256,512,0,1,0},
        {8,256,512,65,1,0},{8,256,512,64,0,0},{8,256,512,64,4097,0},
        {8,256,512,64,1,24}};
    for(unsigned i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i) {
        const uint32_t *a=invalid[i];
        CHECK(lie_glm53_mmq_heads_make(a[0],a[1],a[2],a[3],a[4],a[5],&p,&e)==LIE_INVALID);
        CHECK(!memcmp(&p,&prior,sizeof(p)));
    }
    const uint32_t formats[]={0,10,12,16,30,UINT32_MAX};
    for(unsigned i=0;i<6;++i) {
        CHECK(lie_glm53_mmq_heads_make(formats[i],256,512,64,1,0,&p,&e)==LIE_UNSUPPORTED);
        CHECK(!memcmp(&p,&prior,sizeof(p)));
    }
    CHECK(lie_glm53_mmq_heads_make(8,16384,1,64,1024,0,&p,&e)==LIE_RESOURCE_LIMIT);
    CHECK(!memcmp(&p,&prior,sizeof(p)));
    CHECK(lie_glm53_mmq_heads_make(8,256,154880,64,2048,0,&p,&e)==LIE_RESOURCE_LIMIT);
    CHECK(!memcmp(&p,&prior,sizeof(p)));
    CHECK(lie_glm53_mmq_heads_make(8,16384,154880,64,1,0,&p,&e)==LIE_RESOURCE_LIMIT);
    CHECK(!memcmp(&p,&prior,sizeof(p)));
    CHECK(lie_glm53_mmq_heads_make(8,256,512,64,2048,0,NULL,&e)==LIE_INVALID);
    CHECK(lie_glm53_mmq_heads_make(8,256,512,64,2048,0,&p,NULL)==LIE_OK);
    printf("CPU Flash per-head matrix layout fixture: %u checks pass; no GPU or numerical forward; "
        "packed64x2048xKp512=%zu bytes\n",checks,p.packed_bytes);
    return 0;
}
