/* SPDX-License-Identifier: MIT */
/* Synthetic exhaustive fields and optional read-only original GGUF slices. */
#include "lie/qwen4exp_expert_pack.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *allocate(size_t bytes) {
    unsigned char *p=malloc(bytes);assert(p);return p;
}
static void check(uint32_t kind,uint32_t n,uint32_t k,uint32_t logical,
    const unsigned char *a,const unsigned char *b) {
    lie_expert_pack_layout p={0};
    assert(lie_expert_pack_plan(kind,n,k,logical,&p,NULL)==LIE_OK);
    unsigned char *packed=allocate((size_t)p.packed_bytes);
    unsigned char *copy0=allocate((size_t)p.source_bytes);
    unsigned char *copy1=kind==LIE_EXPERT_PACK_IQ2_PAIR?allocate((size_t)p.source_bytes):NULL;
    memset(copy0,0xa5,(size_t)p.source_bytes);
    if(copy1)memset(copy1,0x5a,(size_t)p.source_bytes);
    assert(lie_expert_pack(&p,a,b,packed,(size_t)p.packed_bytes,NULL)==LIE_OK);
    assert(lie_expert_unpack(&p,packed,(size_t)p.packed_bytes,copy0,copy1,NULL)==LIE_OK);
    assert(!memcmp(a,copy0,(size_t)p.source_bytes));
    if(copy1)assert(!memcmp(b,copy1,(size_t)p.source_bytes));
    assert(lie_expert_pack(&p,a,b,packed,(size_t)p.packed_bytes-1u,NULL)==LIE_INVALID);
    assert(lie_expert_pack(&p,a,b,(void *)a,(size_t)p.packed_bytes,NULL)==LIE_INVALID);
    free(packed);free(copy0);free(copy1);
}
static void synthetic(void) {
    const uint32_t n=64u,k=768u;
    lie_expert_pack_layout iq,q2;
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,&iq,NULL)==LIE_OK);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,&q2,NULL)==LIE_OK);
    assert(iq.source_bytes==64u*3u*66u&&iq.packed_bytes==2u*iq.source_bytes);
    assert(q2.source_bytes==64u*3u*84u&&q2.packed_bytes==q2.source_bytes);
    unsigned char *a=allocate((size_t)iq.source_bytes),*b=allocate((size_t)iq.source_bytes);
    unsigned char *c=allocate((size_t)q2.source_bytes);
    for(size_t i=0;i<(size_t)iq.source_bytes;++i) {
        a[i]=(unsigned char)i;b[i]=(unsigned char)(255u-i);
    }
    for(size_t i=0;i<(size_t)q2.source_bytes;++i)c[i]=(unsigned char)(i*37u+11u);
    check(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,a,b);
    check(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,c,NULL);
    /* Each possible code byte and Q2 scale/minimum nibble occurs in every
     * position over the 32-row x 3-block sample; exact inversion proves the
     * decoder receives identical signs, table indices and half scale bits. */
    for(unsigned value=0;value<256u;++value) {
        memset(a,value,(size_t)iq.source_bytes);
        memset(b,255u-value,(size_t)iq.source_bytes);
        memset(c,value,(size_t)q2.source_bytes);
        check(LIE_EXPERT_PACK_IQ2_PAIR,n,k,k,a,b);
        check(LIE_EXPERT_PACK_Q2_DOWN,n,k,640u,c,NULL);
    }
    free(a);free(b);free(c);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,32u,640u,640u,&q2,NULL)==LIE_INVALID);
    assert(lie_expert_pack_plan(LIE_EXPERT_PACK_Q2_DOWN,32u,768u,769u,&q2,NULL)==LIE_INVALID);
}
static void real_slices(const char *path) {
    lie_gguf_file *file=NULL;lie_error e={0};
    assert(lie_gguf_open(path,&file,&e)==LIE_OK);
    const char *names[]={"blk.0.ffn_gate_exps.weight","blk.0.ffn_up_exps.weight",
                         "blk.0.ffn_down_exps.weight"};
    size_t index[3];const lie_gguf_tensor_info *info[3];
    for(unsigned m=0;m<3u;++m) {
        index[m]=lie_gguf_tensor_find(file,names[m]);
        assert(index[m]!=SIZE_MAX);
        info[m]=lie_gguf_tensor_at(file,index[m]);assert(info[m]);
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
    check(LIE_EXPERT_PACK_Q2_DOWN,32u,(uint32_t)info[2]->dimensions[0],640u,c,NULL);
    free(a);free(b);free(c);lie_gguf_close(&file);
}
int main(int argc,char **argv) {
    assert(argc==1||argc==2);synthetic();
    if(argc==2)real_slices(argv[1]);
    puts(argc==2?"Qwen4Exp expert pack synthetic and real slices PASS":
                 "Qwen4Exp expert pack synthetic PASS");
    return 0;
}
