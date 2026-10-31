/* SPDX-License-Identifier: MIT */
#include "hc-down-packed-graph.h"
#include "hc-graph-comparison.h"
#include <assert.h>
#include <stdio.h>
int main(void){
    unsigned refused=0;
    lie_qwen_hc_down_chain_bindings b={(void*)(uintptr_t)0x100000000,(void*)(uintptr_t)0x200000000,
        (float*)(uintptr_t)0x300000000,(void*)(uintptr_t)0x400000000,
        320u*10240*2,2048u*10240*2,2048u*320*4,2048u*320*2,2048,320,10240,4};
    void *args[]={&b.weights,&b.input,&b.activated,&b.half};
    uint32_t grid[]={5,64,1},block[]={256,1,1};
    for(unsigned arm=0;arm<3;++arm){
        grid[1]=arm==2?32:64;
        assert(lie_hcd_packed_graph_node(&b,args,4,grid,block,0,arm));
#define REFUSE(B,A,C,G,T,L,V) do{assert(!lie_hcd_packed_graph_node(B,A,C,G,T,L,V));++refused;}while(0)
        REFUSE(NULL,args,4,grid,block,0,arm);REFUSE(&b,NULL,4,grid,block,0,arm);
        REFUSE(&b,args,4,NULL,block,0,arm);REFUSE(&b,args,4,grid,NULL,0,arm);
        REFUSE(&b,args,4,grid,block,1,arm);REFUSE(&b,args,10,grid,block,0,arm);
        REFUSE(&b,args,0,grid,block,0,arm);REFUSE(&b,args,4,grid,block,0,3);
        for(unsigned i=0;i<4;++i){
            void *saved=args[i];args[i]=NULL;REFUSE(&b,args,4,grid,block,0,arm);args[i]=saved;
            unsigned char bad[sizeof(void*)];memcpy(bad,args[i],sizeof bad);bad[0]^=1;args[i]=bad;
            REFUSE(&b,args,4,grid,block,0,arm);args[i]=saved;
        }
        for(unsigned i=0;i<3;++i){
            grid[i]^=1;REFUSE(&b,args,4,grid,block,0,arm);grid[i]^=1;
            block[i]^=1;REFUSE(&b,args,4,grid,block,0,arm);block[i]^=1;
        }
        b.rows=2047;REFUSE(&b,args,4,grid,block,0,arm);b.rows=2048;
    }
    assert(refused==69);
    assert(lie_hc_graph_comparison_valid("parent","candidate",4,4,true,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS));
    assert(!lie_hc_graph_comparison_valid("parent","parent",4,4,true,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS));
    printf("{\"passed\":true,\"GPU_used\":false,\"three_exact_four_pointer_roles\":true,\"refused\":%u}\n",refused);
}
