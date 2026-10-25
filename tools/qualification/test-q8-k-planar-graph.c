/* SPDX-License-Identifier: MIT */
#include "q8-k-planar-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    unsigned rejected=0,accepted=0;
    for(unsigned shape=0;shape<2;++shape)for(unsigned arm=0;arm<2;++arm) {
        lie_q8_k_planar_graph_binding b={0};b.request=(lie_qwen_dense_request){
            .storage_type=LIE_GGUF_Q8_0,.k=2560,.m=shape?13312:16384,.rows=1};
        assert(lie_qwen_q8_planar_plan_make(b.request.m,2560,SIZE_MAX,&b.plan));
        b.source=(void *)(uintptr_t)0x10000000;b.source_bytes=b.plan.source_bytes;
        b.io=(lie_q8_k_planar_binding){.mirror=(void *)(uintptr_t)0x20000000,
            .input=(void *)(uintptr_t)0x30000000,.output=(float *)(uintptr_t)0x40000000,
            .mirror_bytes=b.plan.mirror_bytes,.input_bytes=2880,
            .output_bytes=(size_t)b.request.m*4};
        uintptr_t values[4]={arm?(uintptr_t)b.io.mirror:(uintptr_t)b.source,
            arm?(uintptr_t)b.io.mirror+b.plan.scales_offset:(uintptr_t)b.io.input,
            arm?(uintptr_t)b.io.input:(uintptr_t)b.io.output,(uintptr_t)b.io.output};
        void *args[4]={values,values+1,values+2,values+3};
        uint32_t grid[3]={b.request.m,1,1},block[3]={64,1,1};size_t n=arm?4:3;
#define OK() lie_q8_k_planar_graph_node(&b,arm,args,n,grid,block,0)
#define BAD(expr) do { assert(!(expr));++rejected; } while(0)
        assert(OK());++accepted;
        BAD(lie_q8_k_planar_graph_node(NULL,arm,args,n,grid,block,0));
        BAD(lie_q8_k_planar_graph_node(&b,2,args,n,grid,block,0));
        BAD(lie_q8_k_planar_graph_node(&b,arm,NULL,n,grid,block,0));
        BAD(lie_q8_k_planar_graph_node(&b,arm,args,n,NULL,block,0));
        BAD(lie_q8_k_planar_graph_node(&b,arm,args,n,grid,NULL,0));
        BAD(lie_q8_k_planar_graph_node(&b,arm,args,n,grid,block,4));
        for(size_t k=0;k<6;++k)if(k!=n)
            BAD(lie_q8_k_planar_graph_node(&b,arm,args,k,grid,block,0));
        for(size_t k=0;k<n;++k) {
            for(unsigned bit=0;bit<64;++bit) {
                values[k]^=(uintptr_t)1<<bit;BAD(OK());values[k]^=(uintptr_t)1<<bit;
            }
            void *saved=args[k];args[k]=NULL;BAD(OK());args[k]=saved;
        }
        for(unsigned k=0;k<3;++k){++grid[k];BAD(OK());--grid[k];
            ++block[k];BAD(OK());--block[k];}
        lie_q8_k_planar_graph_binding saved=b;
        b.source=NULL;BAD(OK());b=saved;
        --b.source_bytes;BAD(OK());b=saved;
        b.source=(void *)(UINTPTR_MAX-1);BAD(OK());b=saved;
        b.source=(char *)b.source+1;BAD(OK());b=saved;
        b.source=b.io.mirror;BAD(OK());b=saved;
        b.source=b.io.input;BAD(OK());b=saved;
        b.source=b.io.output;BAD(OK());b=saved;
        ++b.plan.scales_offset;BAD(OK());b=saved;
        b.request.prefill=true;BAD(OK());b=saved;
        assert(OK());
#undef OK
#undef BAD
    }
    printf("Q8 input graph: %u accepted native/planar nodes, %u argument/extent/geometry refusals; CPU only\n",accepted,rejected);
}
