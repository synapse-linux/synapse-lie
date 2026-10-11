/* SPDX-License-Identifier: MIT */
#include "lie/qwen_ngram.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ngram_golden.h"
static void reference(const lie_qwen_ngram_info *i,const int32_t *seq,unsigned row,uint64_t *out) {
    /* Direct segment scan and independent per-order hash, no rolling history. */
    unsigned begin=0;for(unsigned at=0;at<row;++at)if((uint32_t)seq[at]==i->eos)begin=at+1;
    for(unsigned order=2;order<=i->n;++order) {
        uint64_t h=0;
        for(unsigned lag=0;lag<order;++lag) { unsigned token=row>=begin+lag?(unsigned)seq[row-lag]:i->eos;h^=token*i->multipliers[lag]; }
        unsigned base=(order-2)*i->heads_per_ngram;
        for(unsigned k=0;k<i->heads_per_ngram;++k)out[base+k]=h%i->sizes[base+k]+i->offsets[base+k];
    }
}
int main(void) {
    lie_error e={0};lie_qwen_ngram *p=NULL;
    lie_qwen_mlx_config c={.vocab=248320,.ple_eos=248044,.ple_count=1,.ple_dim=2560,.ngram_size=3,.ngram_heads=8,.ngram_vocab_base=20000000,.ngram_divisor=128,.ngram_seed=1234};
    assert(lie_qwen_ngram_create(&c,0,&p,&e)==LIE_OK);lie_qwen_ngram_info i;
    assert(lie_qwen_ngram_get_info(p,&i,&e)==LIE_OK && i.rows==320001536 && i.head_dim==160);
    assert(!memcmp(i.multipliers,golden_multipliers,sizeof(golden_multipliers)));
    assert(!memcmp(i.sizes,golden_sizes,sizeof(golden_sizes)) && !memcmp(i.offsets,golden_offsets,sizeof(golden_offsets)));
    int32_t h[]={248044,248044},t[]={0,1,248044,248044,7,248319,42};uint64_t got[112];
    assert(lie_qwen_ngram_ids(p,h,t,7,got,112,&e)==LIE_OK && !memcmp(got,golden_ids,sizeof(got)));
    uint64_t saved[112];memcpy(saved,got,sizeof(got));
    t[6]=-1;assert(lie_qwen_ngram_ids(p,h,t,7,got,112,&e)==LIE_INVALID && !memcmp(saved,got,sizeof(got)));t[6]=42;
    assert(lie_qwen_ngram_ids(p,h,t,7,got,111,&e)==LIE_BUFFER_SMALL && !memcmp(saved,got,sizeof(got)));
    assert(lie_qwen_ngram_ids(p,h,t,0,got,112,&e)==LIE_INVALID);
    assert(lie_qwen_ngram_ids(p,h,t,1,(uint64_t*)(uintptr_t)(UINTPTR_MAX-7),112,&e)==LIE_INVALID);
    assert(lie_qwen_ngram_ids(p,h,t,1,(uint64_t*)h,112,&e)==LIE_INVALID);
    int32_t next[2];for(unsigned keep=0;keep<=7;++keep) {
        int32_t seq[9];memcpy(seq,h,sizeof(h));memcpy(seq+2,t,sizeof(t));
        assert(lie_qwen_ngram_history(p,h,t,keep,next,&e)==LIE_OK && !memcmp(next,seq+keep,sizeof(next)));
        assert(lie_qwen_ngram_history(p,seq,seq+2,keep,seq,&e)==LIE_OK && !memcmp(seq,next,sizeof(next)));
    }
    assert(lie_qwen_ngram_history(p,h,NULL,0,next,&e)==LIE_OK && !memcmp(h,next,sizeof(h)));
    lie_qwen_ngram_destroy(&p);lie_qwen_ngram_destroy(&p);
    /* Orders 2..8, ordinal prime offsets and nontrivial prefix acceptance. */
    for(unsigned n=2;n<=8;++n)for(unsigned ordinal=0;ordinal<3;++ordinal) {
        c=(lie_qwen_mlx_config){.vocab=101,.ple_eos=99,.ple_count=3,.ple_dim=(n-1)*2*32,.ngram_size=n,.ngram_heads=2,.ngram_vocab_base=17,.ngram_divisor=16,.ngram_seed=UINT32_MAX};
        assert(lie_qwen_ngram_create(&c,ordinal,&p,&e)==LIE_OK);assert(lie_qwen_ngram_get_info(p,&i,&e)==LIE_OK);
        int32_t seq[135],history[7];for(unsigned j=0;j<135;++j)seq[j]=j%11<3?99:(int32_t)((j*7919)%101);
        memcpy(history,seq,(n-1)*4);uint64_t ids[128*14],expected[14],chunks[128*14];
        assert(lie_qwen_ngram_ids(p,history,seq+n-1,128,ids,128*14,&e)==LIE_OK);
        for(unsigned row=0;row<128;++row) { reference(&i,seq,row+n-1,expected);assert(!memcmp(ids+row*i.heads,expected,i.heads*8)); }
        for(unsigned at=0;at<128;) {
            unsigned rows=at%7+1;if(rows>128-at)rows=128-at;
            assert(lie_qwen_ngram_ids(p,history,seq+n-1+at,rows,chunks+at*i.heads,(128-at)*i.heads,&e)==LIE_OK);
            assert(lie_qwen_ngram_history(p,history,seq+n-1+at,rows,history,&e)==LIE_OK);at+=rows;
        }
        assert(!memcmp(chunks,ids,128*i.heads*8));assert(!memcmp(history,seq+128,(n-1)*4));lie_qwen_ngram_destroy(&p);
    }
    c.ngram_size=1;assert(lie_qwen_ngram_create(&c,0,&p,&e)==LIE_INVALID && !p);c.ngram_size=8;
    c.ngram_heads=65;assert(lie_qwen_ngram_create(&c,0,&p,&e)==LIE_INVALID && !p);c.ngram_heads=2;
    c.ngram_vocab_base=UINT32_MAX;assert(lie_qwen_ngram_create(&c,0,&p,&e)==LIE_UNSUPPORTED && !p);
    /* Antirez's explicit vocab/offset table coexists with the shared MLX
     * object API and keeps its own 64-head geometry. */
    lie_qwen_ngram_options explicit={0};lie_qwen_ngram_options_init(&explicit);
    explicit.order=3;explicit.heads_per_order=2;explicit.eos_token=99;
    explicit.multipliers[0]=1;explicit.multipliers[1]=3;explicit.multipliers[2]=5;
    explicit.vocab[0]=10;explicit.vocab[1]=20;explicit.vocab[2]=30;explicit.vocab[3]=40;
    explicit.offsets[0]=0;explicit.offsets[1]=10;explicit.offsets[2]=20;explicit.offsets[3]=30;
    int32_t explicit_history[]={2,1},explicit_tokens[]={4,99,6},explicit_tail[2];
    uint32_t explicit_rows[12];const uint32_t expected_rows[]={2,12,27,37,1,21,31,51,3,13,32,62};
    assert(lie_qwen_ngram_plan(&explicit,explicit_history,2,explicit_tokens,3,
                               explicit_rows,12,explicit_tail,2));
    assert(!memcmp(explicit_rows,expected_rows,sizeof(expected_rows)));
    assert(explicit_tail[0]==6 && explicit_tail[1]==99);
    uint32_t preserved_rows[12];int32_t preserved_tail[2];
    memcpy(preserved_rows,explicit_rows,sizeof(preserved_rows));
    memcpy(preserved_tail,explicit_tail,sizeof(preserved_tail));explicit_tokens[2]=-1;
    assert(!lie_qwen_ngram_plan(&explicit,explicit_history,2,explicit_tokens,3,
                                explicit_rows,12,explicit_tail,2));
    assert(!memcmp(explicit_rows,preserved_rows,sizeof(preserved_rows)) &&
           !memcmp(explicit_tail,preserved_tail,sizeof(preserved_tail)));
    puts("N-gram golden vectors, explicit Antirez rows, EOS, prefixes and validation: PASS (CPU ONLY)");return 0;
}
