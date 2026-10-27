/* SPDX-License-Identifier: MIT */
/* Decode actual generated Q8/F16 payload bytes into exact integer references.
 * Independent of lie_aq_raw_numerator's index-derived implementation. */
#include "attention-fixed-shape-data.h"
#include "artifact_sha256.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    const size_t bytes=(size_t)13312*80*34,count=(size_t)3*3*3*13312;
    uint8_t *w=(uint8_t *)malloc(bytes);int32_t *refs=(int32_t *)calloc(count,sizeof(int32_t));
    assert(w&&refs);uint16_t input[3*2560];unsigned produced=0;
    for(unsigned wb=0;wb<3;++wb) {
        assert(lie_aq_fill_weights(w,bytes,wb));
        for(unsigned xb=0;xb<3;++xb) {
            assert(lie_aq_fill_input(input,3*2560,3,xb));
            int decoded[3*2560];
            for(unsigned k=0;k<3*2560;++k) {
                const unsigned e=(input[k]>>10)&31u,f=input[k]&1023u;
                assert((!e&&!f)||(e>=9&&e<=11));
                decoded[k]=!e?0:(int)((1024u+f)>>(19-e));
                if(input[k]&0x8000u)decoded[k]=-decoded[k];
            }
            for(unsigned t=0;t<3;++t)for(unsigned row=0;row<13312;++row) {
                int32_t value=0;
                for(unsigned block=0;block<80;++block) {
                    const uint8_t *p=w+((size_t)row*80+block)*34;
                    const unsigned bits=p[0]|(unsigned)p[1]<<8,e=(bits>>10)&31u;
                    if(!bits)continue;
                    assert(e>=2&&e<=5&&!(bits&1023));
                    const int factor=(bits&0x8000u?-1:1)*(1<<(e-2));
                    for(unsigned c=0;c<32;++c) {
                        const int code=p[c+2]<128?p[c+2]:(int)p[c+2]-256;
                        value+=factor*code*decoded[t*2560+block*32+c];
                    }
                }
                assert(value>=-13107200&&value<=13107200);
                refs[(((size_t)wb*3+xb)*3+t)*13312+row]=value;++produced;
                if(row%257==0) {int32_t other=0;assert(lie_aq_raw_numerator(wb,xb,row,t,&other)&&other==value);}
            }
        }
    }
    assert(produced==count);const int fd=open(argv[1],O_CREAT|O_EXCL|O_WRONLY,0600);assert(fd>=0);
    FILE *f=fdopen(fd,"wb");assert(f);assert(fwrite("LIEAQI01",1,8,f)==8);
    lie_artifact_sha256 state;char digest[65];lie_artifact_sha256_init(&state);lie_artifact_sha256_update(&state,"LIEAQI01",8);
    for(size_t i=0;i<count;++i) {
        const uint32_t word=(uint32_t)refs[i];const uint8_t out[4]={(uint8_t)word,(uint8_t)(word>>8),(uint8_t)(word>>16),(uint8_t)(word>>24)};
        assert(fwrite(out,1,4,f)==4);lie_artifact_sha256_update(&state,out,4);
    }
    assert(!fflush(f)&&!fsync(fd)&&!fclose(f));lie_artifact_sha256_finish(&state,digest);
    free(refs);free(w);
    printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,\"literal_integer_references\":%u,\"sha256\":\"%s\"}\n",produced,digest);
    return 0;
}
