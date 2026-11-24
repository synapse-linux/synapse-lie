/* SPDX-License-Identifier: MIT */
/* Check the actual shared graph/bank operands, not device results. */
#include "q8-encoded-fixture.h"
#include "lie/qwen_vector.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static void rounded(const lie_q8_reference_view *v,float *output) {
    for (uint32_t row=0;row<v->m;++row) {
        double value,l1;
        assert(lie_q8_reference_row(v,row,&value,&l1)==LIE_Q8_REFERENCE_PASS);
        output[row]=(float)value;
    }
}
int main(void) {
    const uint32_t shapes[][2]={{2560,6144},{2560,640},{2560,2560},
        {10240,2560},{512,2560},{128,2560},{13,96},{1,32},{17,544}};
    size_t graph_cases=0,bank_cases=0,rows=0,refusals=0;
    for (size_t index=0;index<sizeof shapes/sizeof shapes[0];++index) {
        uint32_t m=shapes[index][0],k=shapes[index][1];lie_qwen_vector_plan plan;
        assert(lie_qwen_vector_native_plan_make(1,m,k,false,&plan));
        size_t wb=(size_t)m*(k/32)*34,xb=(size_t)plan.input_stride*36,ob=(size_t)m*4;
        unsigned char *w=malloc(wb),*x=malloc(xb),*original_w=malloc(wb),*previous_x=malloc(xb);
        float *output=malloc(ob),*previous=malloc(ob);
        assert(w&&x&&original_w&&previous_x&&output&&previous);
        lie_q8_reference_view v={w,x,wb,xb,k,m,plan.input_stride};
        assert(lie_q8_reference_fixture_variant(&v,0,0,0));
        memcpy(original_w,w,wb);memcpy(previous_x,x,xb);rounded(&v,previous);
        for (unsigned change=1;change<=3;++change) {
            assert(lie_q8_reference_fixture_variant(&v,0,change,0));rounded(&v,output);
            assert(!memcmp(w,original_w,wb)&&memcmp(x,previous_x,xb));
            assert(!lie_q8_reference_parent_bits(previous,m,output,m));
            lie_q8_reference_result result;
            assert(lie_q8_reference_check(&v,output,m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_PASS);
            assert(result.rows_checked==m);rows+=m;++graph_cases;
            for (unsigned group=0;group<k/32;++group)
                assert(lie_q8_reference_u16(x+(size_t)group*36+2)==0x7e01u);
            if (k/32<plan.input_stride)
                for (size_t at=(size_t)(k/32)*36;at<xb;++at)assert(x[at]==0xa7);
            memcpy(previous,output,ob);memcpy(previous_x,x,xb);
        }
        if (index<6)for (unsigned bank=1;bank<=3;++bank) {
            assert(lie_q8_reference_fixture_variant(&v,0,0,bank));rounded(&v,output);
            assert(!memcmp(w,original_w,wb)&&memcmp(x,previous_x,xb));
            assert(!lie_q8_reference_parent_bits(previous,m,output,m));
            lie_q8_reference_result result;
            assert(lie_q8_reference_check(&v,output,m,1e-5,1e-9,&result)==LIE_Q8_REFERENCE_PASS);
            assert(result.rows_checked==m);rows+=m;++bank_cases;
            memcpy(previous,output,ob);memcpy(previous_x,x,xb);
        }
        assert(!lie_q8_reference_fixture_variant(&v,0,4,0));++refusals;
        assert(!lie_q8_reference_fixture_variant(&v,0,0,4));++refusals;
        assert(!lie_q8_reference_fixture_variant(&v,5,0,0));++refusals;
        assert(!memcmp(w,original_w,wb)&&!memcmp(x,previous_x,xb));
        free(previous);free(output);free(previous_x);free(original_w);free(x);free(w);
    }
    assert(graph_cases==27&&bank_cases==18&&rows==111453&&refusals==27);
    printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,"
           "\"changed_graph_fixtures\":%zu,\"rotating_bank_fixtures\":%zu,"
           "\"positive_FP64_rows\":%zu,\"variant_refusals\":%zu,"
           "\"actual_GPU_graphs_qualified\":false}\n",graph_cases,bank_cases,rows,refusals);
    return 0;
}
