/* SPDX-License-Identifier: MIT */
/* Pure C17 span/geometry/ownership checks; no device or model execution. */
#include "attention-query-group.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned checks;
#define CHECK(value) do {++checks;assert(value);} while(0)
static lie_diag_attention_query_group_view view(unsigned rows,unsigned start,bool last) {
    const size_t bytes=(size_t)rows*24*256*4;
    const size_t kv=(size_t)(start+rows)*2*256*2;
    return (lie_diag_attention_query_group_view){
        .q=(const float*)UINT64_C(0x1000000000),.gate=(const float*)UINT64_C(0x2000000000),
        .k=(const void*)UINT64_C(0x3000000000),.v=(const void*)UINT64_C(0x4000000000),
        .mask=(const uint32_t*)UINT64_C(0x5000000000),.out=(float*)UINT64_C(0x6000000000),
        .q_bytes=bytes,.gate_bytes=bytes,.k_bytes=kv,.v_bytes=kv,
        .mask_bytes=(size_t)rows*2050*4,.out_bytes=bytes,.rows=rows,
        .start_pos=start,.mask_words=2050,.last_only=last};
}
static void refusal(lie_diag_attention_query_group_view v,unsigned width) {
    lie_diag_attention_query_group_plan p,saved;
    memset(&p,0xa5,sizeof(p));memcpy(&saved,&p,sizeof(p));
    CHECK(!lie_diag_attention_query_group_plan_make(&v,width,&p));
    CHECK(!memcmp(&p,&saved,sizeof(p)));
}
static void ownership(unsigned rows,bool last,unsigned width) {
    lie_diag_attention_query_group_view v=view(rows,8192,last);
    lie_diag_attention_query_group_plan p;
    CHECK(lie_diag_attention_query_group_plan_make(&v,width,&p));
    const size_t cells=(size_t)rows*24*256;
    unsigned char *seen=calloc(cells,1);CHECK(seen!=NULL);
    const unsigned row_blocks=(width*12+15)/16;
    for(unsigned y=0;y<2;++y)for(unsigned x=0;x<p.native.launch.x;++x) {
        const unsigned linear=y*p.native.launch.x+x;
        const unsigned first=(p.native.first_query_group+linear/2)*width;
        const unsigned kv=linear%2;
        for(unsigned rb=0;rb<row_blocks;++rb)for(unsigned r=0;r<16;++r) {
            const unsigned q=first+(rb*16+r)/12;
            if(q>=rows||rb*16+r>=width*12)continue;
            const unsigned head=kv*12+(rb*16+r)%12;
            for(unsigned dim=0;dim<256;++dim) {
                const size_t cell=((size_t)q*24+head)*256+dim;
                CHECK(cell<cells&&seen[cell]==0);seen[cell]=1;
            }
        }
    }
    for(unsigned row=0;row<rows;++row)for(unsigned head=0;head<24;++head)
        for(unsigned dim=0;dim<256;++dim)
            CHECK(seen[((size_t)row*24+head)*256+dim]==(row>=p.first_output_row));
    free(seen);
}

static void packed_v_view(void) {
    lie_qwen_attention_view dense = view(2048, 0, false);
    dense.mask = NULL;
    dense.mask_bytes = dense.mask_words = 0;
    void *scratch = (void *)UINT64_C(0x8000000000);
    const size_t bytes = 2048u * 512u * sizeof(uint16_t);
    lie_qwen_attention_plan plan;
    CHECK(lie_qwen_attention_packed_v_plan(&dense, scratch, bytes, &plan));
    CHECK(plan.ordered_dense_k16 && !plan.sparse && plan.first_query_group == 0);
    CHECK(plan.launch.x == 128 && plan.launch.y == 12 &&
          plan.launch.z == 1 && plan.launch.threads == 256);
    dense.gate = NULL;
    dense.gate_bytes = 0;
    CHECK(lie_qwen_attention_packed_v_plan(&dense, scratch, bytes, &plan));
    CHECK(!lie_qwen_attention_packed_v_plan(&dense, (void *)dense.v, bytes, &plan));
    CHECK(!lie_qwen_attention_packed_v_plan(&dense, dense.out, bytes, &plan));
    CHECK(!lie_qwen_attention_packed_v_plan(&dense, scratch, bytes - 1, &plan));
    CHECK(!lie_qwen_attention_packed_v_plan(&dense, (void *)(UINTPTR_MAX - 15), bytes, &plan));
    memset(&plan, 0xa5, sizeof(plan));
    lie_qwen_attention_plan saved;
    memcpy(&saved, &plan, sizeof(saved));
    lie_qwen_attention_view bad = dense;
    bad.rows = 2047;
    CHECK(!lie_qwen_attention_packed_v_plan(&bad, scratch, bytes, &plan));
    bad = dense;
    bad.start_pos = 2048;
    CHECK(!lie_qwen_attention_packed_v_plan(&bad, scratch, bytes, &plan));
    bad = dense;
    bad.last_only = true;
    CHECK(!lie_qwen_attention_packed_v_plan(&bad, scratch, bytes, &plan));
    bad = dense;
    bad.mask_words = 1;
    CHECK(!lie_qwen_attention_packed_v_plan(&bad, scratch, bytes, &plan));
    bad = dense;
    --bad.v_bytes;
    CHECK(!lie_qwen_attention_packed_v_plan(&bad, scratch, bytes, &plan));
    CHECK(!memcmp(&plan, &saved, sizeof(plan)));
}

int main(void) {
    _Static_assert(sizeof(uintptr_t)==8,"Qualification targets a64-bit host");
    packed_v_view();
    const unsigned rows[]={1,2,3,4,5,7,15,16,17,511,1025,2047,2048};
    const unsigned starts[]={0,3,6144,30720,65535,65536,129024,260096};
    for(unsigned a=0;a<sizeof(rows)/sizeof(rows[0]);++a)
        for(unsigned b=0;b<sizeof(starts)/sizeof(starts[0]);++b)
            for(unsigned last=0;last<2;++last)for(unsigned width=1;width<=4;width+=3) {
                lie_diag_attention_query_group_view v=view(rows[a],starts[b],last!=0);
                lie_diag_attention_query_group_plan p;
                lie_qwen_attention_plan native;
                CHECK(lie_diag_attention_query_group_plan_make(&v,width,&p));
                CHECK(lie_qwen_attention_wmma_plan(v.rows,v.start_pos,24,2,256,4,2050,
                                                  true,v.last_only,false,&native,NULL));
                const unsigned first=last?(v.rows-1)/4*4:0;
                CHECK(p.queries_per_CTA==width&&p.first_output_row==first&&p.output_rows==v.rows-first);
                CHECK(p.native.first_query_group==(width==1?first:first/4));
                CHECK(p.native.launch.x==(v.rows+width-1)/width-p.native.first_query_group);
                CHECK(p.native.launch.y==2&&p.native.launch.z==1&&p.native.launch.threads==256);
                CHECK(p.native.mask_capacity==2048&&p.native.sparse&&p.native.late_v==(v.start_pos>=65536));
                if(width==4)CHECK(p.native.launch.x==native.launch.x&&
                    p.native.first_query_group==native.first_query_group&&p.native.late_v==native.late_v);
            }
    lie_diag_attention_query_group_view good=view(7,8192,false),bad;
    for(unsigned width=0;width<7;++width)if(width!=1&&width!=4)refusal(good,width);
#define BAD(statement) do {bad=good;statement;refusal(bad,1);} while(0)
    BAD(bad.rows=0);BAD(bad.rows=2049);BAD(bad.start_pos=UINT32_MAX);
    BAD(bad.start_pos=262144);BAD(bad.mask_words=0);BAD(bad.mask_words=2051);
    BAD(bad.mask_words=1);BAD(bad.q=NULL);BAD(bad.k=NULL);BAD(bad.v=NULL);
    BAD(bad.mask=NULL);BAD(bad.out=NULL);BAD(bad.q_bytes--);BAD(bad.k_bytes--);
    BAD(bad.v_bytes--);BAD(bad.mask_bytes--);BAD(bad.gate_bytes--);BAD(bad.out_bytes--);
    BAD(bad.q=(const float*)((uintptr_t)bad.q+4));
    BAD(bad.k=(const void*)((uintptr_t)bad.k+2));
    BAD(bad.v=(const void*)((uintptr_t)bad.v+2));
    BAD(bad.mask=(const uint32_t*)((uintptr_t)bad.mask+1));
    BAD(bad.gate=(const float*)((uintptr_t)bad.gate+1));
    BAD(bad.out=(float*)((uintptr_t)bad.out+1));
    BAD(bad.gate=NULL);BAD(bad.q_bytes=SIZE_MAX);BAD(bad.out_bytes=SIZE_MAX);
    BAD(bad.mask=(const uint32_t*)(UINTPTR_MAX-3));
    BAD(bad.out=(float*)bad.q);BAD(bad.out=(float*)bad.gate);
    BAD(bad.out=(float*)bad.k);BAD(bad.out=(float*)bad.v);BAD(bad.out=(float*)bad.mask);
    lie_diag_attention_query_group_plan p;
    CHECK(!lie_diag_attention_query_group_plan_make(NULL,1,&p));
    CHECK(!lie_diag_attention_query_group_plan_make((const void*)((uintptr_t)&good+1),1,&p));
    CHECK(!lie_diag_attention_query_group_plan_make(&good,1,NULL));
    CHECK(!lie_diag_attention_query_group_plan_make(&good,1,(void*)((uintptr_t)&p+1)));
    CHECK(!lie_diag_attention_query_group_plan_make(&good,1,(void*)good.q));
    CHECK(!lie_diag_attention_query_group_plan_make(&good,1,(void*)good.out));
    CHECK(!lie_diag_attention_query_group_plan_make(&good,1,(void*)&good));
    bad=good;bad.out=(float*)&bad;
    CHECK(!lie_diag_attention_query_group_plan_make(&bad,1,&p));
    good.gate=NULL;good.gate_bytes=0;
    CHECK(lie_diag_attention_query_group_plan_make(&good,1,&p));
    for(unsigned i=0;i<5;++i) {
        const unsigned counts[]={1,3,7,17,2048};
        for(unsigned last=0;last<2;++last)for(unsigned width=1;width<=4;width+=3)
            ownership(counts[i],last!=0,width);
    }
    printf("attention query-group C17 checks: %u; GPU/model used: false\n",checks);
    return 0;
}
