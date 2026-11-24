/* SPDX-License-Identifier: MIT */
#include "q8-k-planar-binding.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static unsigned refusals;
static void refuse(const lie_q8_k_planar_binding *b,const lie_qwen_dense_request *r,
                   const lie_qwen_q8_planar_plan *p) {
    lie_qwen_vector_plan out,before;
    memset(&out,0xa5,sizeof(out));before=out;
    assert(!lie_q8_k_planar_bind(b,r,p,&out));
    assert(!memcmp(&out,&before,sizeof(out)));
    ++refusals;
}

int main(void) {
    unsigned words=0;
    for(unsigned shape=0;shape<2;++shape) {
        const uint32_t m=shape?13312:16384;
        lie_qwen_dense_request r={.storage_type=LIE_GGUF_Q8_0,.k=2560,.m=m,.rows=1};
        lie_qwen_q8_planar_plan p;
        assert(lie_qwen_q8_planar_plan_make(m,2560,SIZE_MAX,&p));
        lie_q8_k_planar_binding b={.mirror=(void *)(uintptr_t)0x10000000,
            .input=(void *)(uintptr_t)0x20000000,.output=(float *)(uintptr_t)0x30000000,
            .mirror_bytes=p.mirror_bytes,.input_bytes=(size_t)p.input_stride*36,
            .output_bytes=(size_t)m*sizeof(float)};
        lie_qwen_vector_plan out;
        assert(lie_q8_k_planar_bind(&b,&r,&p,&out));
        assert(out.grid_x==m&&out.grid_y==1&&out.threads==64&&out.specialization==2);
        refuse(NULL,&r,&p);refuse(&b,NULL,&p);refuse(&b,&r,NULL);
        assert(!lie_q8_k_planar_bind(&b,&r,&p,NULL));++refusals;
#define BAD_PLAN(field) do { lie_qwen_q8_planar_plan q=p; q.field^=1; \
    refuse(&b,&r,&q); } while(0)
        BAD_PLAN(abi_version);BAD_PLAN(m);BAD_PLAN(k);BAD_PLAN(blocks);
        BAD_PLAN(pack_grid);BAD_PLAN(vector_grid);BAD_PLAN(input_stride);
        BAD_PLAN(source_bytes);BAD_PLAN(codes_bytes);BAD_PLAN(scales_offset);
        BAD_PLAN(scales_bytes);BAD_PLAN(mirror_bytes);
#undef BAD_PLAN
#define BAD_REQUEST(field,value) do { lie_qwen_dense_request q=r; q.field=value; \
    refuse(&b,&q,&p); } while(0)
        BAD_REQUEST(storage_type,LIE_GGUF_F16);BAD_REQUEST(storage_type,LIE_GGUF_F32);
        BAD_REQUEST(prefill,true);BAD_REQUEST(rows,0);BAD_REQUEST(rows,2);
        BAD_REQUEST(rows,32);BAD_REQUEST(k,0);BAD_REQUEST(k,2592);
        BAD_REQUEST(m,0);BAD_REQUEST(m,m-1);BAD_REQUEST(m,m+1);
        BAD_REQUEST(m,248320);BAD_REQUEST(m,UINT32_MAX);
#undef BAD_REQUEST
        for(unsigned i=0;i<3;++i) {
            lie_q8_k_planar_binding q=b;
            if(i==0)q.mirror=NULL;else if(i==1)q.input=NULL;else q.output=NULL;
            refuse(&q,&r,&p);
            q=b;
            if(i==0)q.mirror=(char *)q.mirror+1;
            else if(i==1)q.input=(char *)q.input+2;
            else q.output=(float *)((char *)q.output+1);
            refuse(&q,&r,&p);
            q=b;
            if(i==0)q.mirror=(void *)(UINTPTR_MAX-3);
            else if(i==1)q.input=(void *)(UINTPTR_MAX-3);
            else q.output=(float *)(UINTPTR_MAX-3);
            refuse(&q,&r,&p);
            q=b;
            if(i==0)--q.mirror_bytes;else if(i==1)--q.input_bytes;else --q.output_bytes;
            refuse(&q,&r,&p);
        }
        lie_q8_k_planar_binding q=b;q.input=b.mirror;refuse(&q,&r,&p);
        q=b;q.output=(float *)b.mirror;refuse(&q,&r,&p);
        q=b;q.output=(float *)b.input;refuse(&q,&r,&p);
        q=b;q.output=(float *)((char *)b.input+4);refuse(&q,&r,&p);
        q=b;q.input=(char *)b.mirror+p.mirror_bytes-4;refuse(&q,&r,&p);
        /* Every original lane's K8 word belongs to one producer, and the
         * planar word names exactly the original four stored code bytes. */
        unsigned owners[80][8]={{0}};
        for(unsigned wave=0;wave<2;++wave)for(unsigned j=0;j<5;++j)
            for(unsigned lane=0;lane<32;++lane)for(unsigned i=0;i<2;++i) {
                const unsigned step=wave+2*j,kb=lane/4+step*8,word=2*(lane%4)+i;
                assert(kb<80&&word<8);++owners[kb][word];++words;
                const size_t block=(size_t)(m-1)*80+kb;
                assert(block*34+2+word*4+4<=p.source_bytes);
                assert((block*8+word)*4+4<=p.codes_bytes);
                assert(p.scales_offset+block*2+2<=p.mirror_bytes);
            }
        for(unsigned kb=0;kb<80;++kb)for(unsigned word=0;word<8;++word)
            assert(owners[kb][word]==1);
    }
    /* Independent CPU bit-copy oracle, including every16-bit scale pattern.
     * This proves the reference representation, not a GPU pack execution. */
    unsigned scales=0;
    for(unsigned pattern=0;pattern<=UINT16_MAX;++pattern) {
        unsigned char source[34],mirror[34],restored[34];
        const uint16_t bits=(uint16_t)pattern;
        memcpy(source,&bits,2);
        for(unsigned j=0;j<32;++j)source[2+j]=(unsigned char)(pattern*17+j*31);
        memcpy(mirror,source+2,32);memcpy(mirror+32,source,2);
        memcpy(restored,mirror+32,2);memcpy(restored+2,mirror,32);
        assert(!memcmp(restored,source,34));++scales;
    }
    printf("Q8 planar input: %u binding refusals, %u exact K-word owners, %u CPU scale bit patterns; no GPU evidence\n",refusals,words,scales);
}
