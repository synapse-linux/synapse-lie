/* SPDX-License-Identifier: MIT */
/* Synthetic exhaustive fields and optional read-only original GGUF slices. */
#include "lie/qwen4exp_expert_pack.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../kernels/cuda/qwen4exp_iq2xxs_grid.cuh"

static unsigned char *allocate(size_t bytes) {
    unsigned char *p=malloc(bytes);assert(p);return p;
}
/* Compare the expanded representation with the source codebook/sign fields,
 * independently of the packer's level encoder and its parity reduction. */
static void check_expanded(const lie_expert_pack_layout *p,const unsigned char *a,
    const unsigned char *b,const unsigned char *packed) {
    const unsigned char *sources[2]={a,b};
    for(unsigned mat=0;mat<2u;++mat)for(unsigned row=0;row<p->n;++row)
        for(unsigned block=0;block<p->blocks_k;++block) {
            const unsigned char *src=sources[mat]+((size_t)row*p->blocks_k+block)*66u;
            const unsigned char *tile=packed+((size_t)(row/32u)*p->blocks_k+block)*12416u;
            assert(!memcmp(src,tile+(mat*32u+row%32u)*2u,2u));
            for(unsigned group=0;group<8u;++group) {
                const unsigned char *original=src+2u+group*8u;
                const unsigned char *old=tile+128u+((group*2u+mat)*32u+row%32u)*8u;
                const unsigned char *codes=tile+4224u+((group*2u+mat)*32u+row%32u)*16u;
                assert(!memcmp(original,old,8u));
                const uint32_t aux=(uint32_t)original[4]|((uint32_t)original[5]<<8u)|
                    ((uint32_t)original[6]<<16u)|((uint32_t)original[7]<<24u);
                for(unsigned i=0;i<32u;++i) {
                    const unsigned code=(codes[i/2u]>>((i%2u)*4u))&15u;
                    assert((code&3u)<3u);
                    assert((code>>3u)==(i<4u?((aux>>(28u+i))&1u):0u));
                    const int levels[3]={8,25,43};
                    const int expanded=(code&4u)?-levels[code&3u]:levels[code&3u];
                    const uint64_t grid=lie_qwen4exp_iq2xxs_grid[original[i/8u]];
                    const unsigned signs7=(aux>>(7u*(i/8u)))&127u;
                    unsigned parity=0u;
                    for(unsigned bit=0;bit<7u;++bit)parity^=(signs7>>bit)&1u;
                    const unsigned sign=i%8u==7u?parity:(signs7>>(i%8u))&1u;
                    const int magnitude=(int)((grid>>(8u*(i%8u)))&255u);
                    assert(expanded==(sign?-magnitude:magnitude));
                }
            }
        }
}

static void check(uint32_t kind,uint32_t n,uint32_t k,uint32_t logical,
    const unsigned char *a,const unsigned char *b) {
    lie_expert_pack_layout p={0};
    assert(lie_expert_pack_plan(kind,n,k,logical,&p,NULL)==LIE_OK);
    unsigned char *packed=allocate((size_t)p.packed_bytes);
    unsigned char *copy0=allocate((size_t)p.source_bytes);
    unsigned char *copy1=kind!=LIE_EXPERT_PACK_Q2_DOWN?allocate((size_t)p.source_bytes):NULL;
    memset(copy0,0xa5,(size_t)p.source_bytes);
    if(copy1)memset(copy1,0x5a,(size_t)p.source_bytes);
    assert(lie_expert_pack(&p,a,b,packed,(size_t)p.packed_bytes,NULL)==LIE_OK);
    assert(lie_expert_unpack(&p,packed,(size_t)p.packed_bytes,copy0,copy1,NULL)==LIE_OK);
    if(kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED)check_expanded(&p,a,b,packed);
    assert(!memcmp(a,copy0,(size_t)p.source_bytes));
    if(copy1)assert(!memcmp(b,copy1,(size_t)p.source_bytes));
    assert(lie_expert_pack(&p,a,b,packed,(size_t)p.packed_bytes-1u,NULL)==LIE_INVALID);
    assert(lie_expert_pack(&p,a,b,(void *)a,(size_t)p.packed_bytes,NULL)==LIE_INVALID);
    free(packed);free(copy0);free(copy1);
}
static void synthetic(void) {
    const uint32_t n=64u,k=768u;
    lie_expert_pack_layout iq,q2,expanded;
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,&iq,NULL)==LIE_OK);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,&q2,NULL)==LIE_OK);
    assert(iq.source_bytes==64u*3u*66u&&iq.packed_bytes==2u*iq.source_bytes);
    assert(q2.source_bytes==64u*3u*84u&&q2.packed_bytes==q2.source_bytes);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,n,k,k,&expanded,NULL)==LIE_OK);
    assert(expanded.source_bytes==iq.source_bytes);
    assert(expanded.packed_bytes==2u*3u*12416u);
    assert(expanded.host_staging_bytes==2u*expanded.source_bytes+expanded.packed_bytes);
    assert(lie_expert_pack(NULL,NULL,NULL,NULL,0u,NULL)==LIE_INVALID);
    assert(lie_expert_unpack(NULL,NULL,0u,NULL,NULL,NULL)==LIE_INVALID);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,n,k,k-1u,&expanded,NULL)==LIE_INVALID);

    unsigned char *a=allocate((size_t)iq.source_bytes),*b=allocate((size_t)iq.source_bytes);
    unsigned char *c=allocate((size_t)q2.source_bytes);
    for(size_t i=0;i<(size_t)iq.source_bytes;++i) {
        a[i]=(unsigned char)i;b[i]=(unsigned char)(255u-i);
    }
    for(size_t i=0;i<(size_t)q2.source_bytes;++i)c[i]=(unsigned char)(i*37u+11u);
    check(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,a,b);
    check(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,n,k,k,a,b);
    check(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,c,NULL);
    /* Each possible code byte and Q2 scale/minimum nibble occurs in every
     * position over the 32-row x 3-block sample; exact inversion proves the
     * decoder receives identical signs, table indices and half scale bits. */
    for(unsigned value=0;value<256u;++value) {
        memset(a,value,(size_t)iq.source_bytes);
        memset(b,255u-value,(size_t)iq.source_bytes);
        memset(c,value,(size_t)q2.source_bytes);
        check(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,a,b);
        check(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,n,k,k,a,b);
        check(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,c,NULL);
    }
    free(a);free(b);free(c);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,32u,640u,640u,&q2,NULL)==LIE_INVALID);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,32u,768u,769u,&q2,NULL)==LIE_INVALID);
}
static void expanded_grid_sign_product(void) {
    unsigned char a[32u*66u],b[32u*66u];
    for(unsigned index=0;index<256u;++index) {
        for(unsigned row=0;row<32u;++row) {
            a[row*66u]=0x55u;a[row*66u+1u]=0x35u;
            for(unsigned group=0;group<8u;++group) {
                unsigned char *src=a+row*66u+2u+group*8u;
                memset(src,index,4u);
                /* Every codebook index x seven-bit sign pattern, for all
                 * four K8 positions; the scale nibble varies independently. */
                const unsigned signs=(row*8u+group)&127u;
                const uint32_t aux=signs|(signs<<7u)|(signs<<14u)|(signs<<21u)|
                    (((row+group)&15u)<<28u);
                for(unsigned byte=0;byte<4u;++byte)src[4u+byte]=(unsigned char)(aux>>(byte*8u));
            }
        }
        memcpy(b,a,sizeof(a));
        check(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,32u,256u,256u,a,b);
    }
    lie_expert_pack_layout regular,expanded;
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR,640u,2560u,2560u,&regular,NULL)==LIE_OK);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,640u,2560u,2560u,&expanded,NULL)==LIE_OK);
    assert((expanded.packed_bytes-regular.packed_bytes)*512u*48u==UINT64_C(40265318400));
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,
        UINT32_MAX-31u,UINT32_MAX-255u,UINT32_MAX-255u,&expanded,NULL)==LIE_INVALID);
}

static void real_slices(const char *path) {
    lie_gguf_file *file=NULL;lie_error e={0};
    assert(lie_gguf_open(path,&file,&e)==LIE_OK);
    const char *names[]={"blk.0.ffn_gate_exps.weight","blk.0.ffn_up_exps.weight",
                         "blk.0.ffn_down_exps.weight"};
    size_t index[3];const lie_gguf_tensor_info *info[3];
    for(unsigned m=0;m<3u;++m) {
        index[m]=lie_gguf_file_tensor_find(file,names[m]);
        assert(index[m]!=SIZE_MAX);
        info[m]=lie_gguf_file_tensor_at(file,index[m]);assert(info[m]);
    }
    assert(info[0]->type==LIE_GGUF_IQ2_XXS&&info[1]->type==LIE_GGUF_IQ2_XXS);
    assert(info[2]->type==LIE_GGUF_Q2_K);
    lie_expert_pack_layout iq,q2;
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR,32u,
        (uint32_t)info[0]->dimensions[0],(uint32_t)info[0]->dimensions[0],&iq,NULL)==LIE_OK);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,32u,
        (uint32_t)info[2]->dimensions[0],640u,&q2,NULL)==LIE_OK);
    unsigned char *a=allocate((size_t)iq.source_bytes),*b=allocate((size_t)iq.source_bytes);
    unsigned char *c=allocate((size_t)q2.source_bytes);
    assert(lie_gguf_tensor_read(file,index[0],0,a,(size_t)iq.source_bytes,&e)==LIE_OK);
    assert(lie_gguf_tensor_read(file,index[1],0,b,(size_t)iq.source_bytes,&e)==LIE_OK);
    assert(lie_gguf_tensor_read(file,index[2],0,c,(size_t)q2.source_bytes,&e)==LIE_OK);
    check(LIE_EXPERT_PACK_IQ2_PAIR,32u,(uint32_t)info[0]->dimensions[0],
          (uint32_t)info[0]->dimensions[0],a,b);
    check(LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED,32u,(uint32_t)info[0]->dimensions[0],
          (uint32_t)info[0]->dimensions[0],a,b);
    check(LIE_EXPERT_PACK_Q2_DOWN,32u,(uint32_t)info[2]->dimensions[0],640u,c,NULL);
    free(a);free(b);free(c);lie_gguf_close(&file);
}
int main(int argc,char **argv) {
    assert(argc==1||argc==2);synthetic();expanded_grid_sign_product();
    if(argc==2)real_slices(argv[1]);
    puts(argc==2?"Qwen4Exp expert pack synthetic and real slices PASS":
                 "Qwen4Exp expert pack synthetic PASS");
    return 0;
}
