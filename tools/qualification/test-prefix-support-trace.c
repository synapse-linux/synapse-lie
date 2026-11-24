/* SPDX-License-Identifier: MIT */
/* Synthetic history/probability checks. NOT model inference or quality. */
#include "prefix_support_trace.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static const lie_dry_options dry = {LIE_DRY_ABI, sizeof(lie_dry_options), 1, 1.75f, 2, 64};

static void support_and_history(void) {
    uint32_t prompt[]={1,2,1,2,1,2};
    float logits[]={-10,0,0,0,0,-10},before[6];
    memcpy(before,logits,sizeof(logits));
    lie_qual_prefix_support s={0};lie_qual_prefix_support_row row;
    assert(lie_qual_prefix_support_init(&s,6,5,&dry,NULL,0,prompt,6,2));
    assert(lie_qual_prefix_support_add(&s,0,logits,6,1,&row));
    assert(row.raw_rank==1 && row.adjusted_rank>1 && row.dry_changed);
    assert(row.accepted_probability<.25 && row.accepted_probability>=0 && !row.accepted_is_stop);
    assert(!memcmp(before,logits,sizeof(logits)));
    /* The accepted token must have updated DRY for the next causal prefix. */
    assert(lie_qual_prefix_support_add(&s,1,logits,6,2,&row));
    assert(row.adjusted_rank>row.raw_rank && row.dry_changed);
    assert(lie_qual_prefix_support_finish(&s) && s.completed==2);
    row=(lie_qual_prefix_support_row){.raw_rank=999};
    assert(!lie_qual_prefix_support_add(&s,2,logits,6,2,&row) && s.failed && row.raw_rank==999);
    lie_qual_prefix_support_destroy(&s);
}
static void boundaries(void) {
    uint32_t prompt[]={0};float logits[]={30,0,-100};
    lie_qual_prefix_support s={0};lie_qual_prefix_support_row row;
    assert(lie_qual_prefix_support_init(&s,3,2,&dry,NULL,0,prompt,1,1));
    assert(lie_qual_prefix_support_add(&s,0,logits,3,1,&row));
    assert(row.support_count==1 && row.accepted_probability==0 && row.stop_probability==0);
    assert(lie_qual_prefix_support_finish(&s));lie_qual_prefix_support_destroy(&s);
    logits[2]=60;
    assert(lie_qual_prefix_support_init(&s,3,2,&dry,NULL,0,prompt,1,1));
    assert(lie_qual_prefix_support_add(&s,0,logits,3,2,&row));
    assert(row.accepted_is_stop && row.stop_probability==1 && row.accepted_probability==1);
    lie_qual_prefix_support_destroy(&s);
    /* Single-token breaker exempts the accepted token from DRY. */
    uint32_t repetitive[]={1,1,1,1,1};lie_dry_breaker breaker={.head=1};
    logits[0]=logits[1]=logits[2]=0;
    assert(lie_qual_prefix_support_init(&s,3,2,&dry,&breaker,1,repetitive,5,1));
    assert(lie_qual_prefix_support_add(&s,0,logits,3,1,&row));
    assert(!row.dry_changed && row.raw_rank==2 && row.adjusted_rank==2);
    assert(lie_qual_prefix_support_finish(&s));lie_qual_prefix_support_destroy(&s);
}
static void refusals(void) {
    uint32_t prompt[]={0};float logits[]={0,1,2};
    for(unsigned i=0;i<8;++i) {
        lie_qual_prefix_support s={0};lie_qual_prefix_support_row row={.raw_rank=999};
        assert(lie_qual_prefix_support_init(&s,3,2,&dry,NULL,0,prompt,1,2));
        if(i==0)assert(!lie_qual_prefix_support_add(&s,1,logits,3,0,&row));
        if(i==1)assert(!lie_qual_prefix_support_add(&s,0,NULL,3,0,&row));
        if(i==2)assert(!lie_qual_prefix_support_add(&s,0,logits,2,0,&row));
        if(i==3)assert(!lie_qual_prefix_support_add(&s,0,logits,3,3,&row));
        if(i==4)assert(!lie_qual_prefix_support_add(&s,0,logits,3,0,NULL));
        if(i==5){logits[0]=NAN;assert(!lie_qual_prefix_support_add(&s,0,logits,3,0,&row));logits[0]=0;}
        if(i==6){logits[0]=INFINITY;assert(!lie_qual_prefix_support_add(&s,0,logits,3,0,&row));logits[0]=0;}
        if(i==7)assert(!lie_qual_prefix_support_finish(&s));
        assert(s.failed && !s.completed && row.raw_rank==999);
        assert(!lie_qual_prefix_support_add(&s,0,logits,3,0,&row));
        lie_qual_prefix_support_destroy(&s);
    }
    lie_qual_prefix_support s={0};
    assert(!lie_qual_prefix_support_init(&s,1,0,&dry,NULL,0,prompt,1,1));lie_qual_prefix_support_destroy(&s);
    assert(!lie_qual_prefix_support_init(&s,3,3,&dry,NULL,0,prompt,1,1));lie_qual_prefix_support_destroy(&s);
    assert(!lie_qual_prefix_support_init(&s,3,2,&dry,NULL,0,NULL,1,1));lie_qual_prefix_support_destroy(&s);
    assert(!lie_qual_prefix_support_init(&s,3,2,&dry,NULL,0,prompt,1,0));lie_qual_prefix_support_destroy(&s);
}
int main(void) {
    support_and_history();boundaries();refusals();
    puts("Synthetic prefix-support checks passed; NOT-INFERENCE.");return 0;
}
