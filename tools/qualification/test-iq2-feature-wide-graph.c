/* SPDX-License-Identifier: MIT */
#include "iq2-feature-wide-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    int memory=0;
    lie_qwen_routed_bindings b={&memory,&memory,&memory,NULL,NULL,
        &memory,&memory,&memory,&memory,&memory,NULL};
    unsigned refusals=0;
    for(unsigned width=64;width<=128;width*=2)for(unsigned arm=0;arm<2;++arm) {
        lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,width,273,640,2560,false};
        uintptr_t values[12]={(uintptr_t)b.weights,(uintptr_t)b.input,(uintptr_t)b.tiles,
            (uintptr_t)b.bounds,(uintptr_t)b.rows_in,(uintptr_t)b.rows_out,0,
            (uintptr_t)b.output,0,640,2560,(uintptr_t)b.up};
        void *args[12];for(unsigned i=0;i<12;++i)args[i]=&values[i];
        uint32_t grid[3]={arm?5:10,273,1},block[3]={256,1,1};
        assert(lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,0));
        for(unsigned i=0;i<12;++i) {
            uintptr_t old=values[i];values[i]^=1;
            assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,0));++refusals;
            values[i]=old;args[i]=NULL;
            assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,0));++refusals;
            args[i]=&values[i];
        }
        for(unsigned i=0;i<6;++i) {
            uint32_t *dim=i<3?&grid[i]:&block[i-3],old=*dim;*dim=old+1;
            assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,0));++refusals;*dim=old;
        }
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,11,grid,block,0));
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,13,grid,block,0));
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,4));refusals+=3;
        assert(!lie_iq2_feature_graph_node(NULL,&b,arm!=0,args,12,grid,block,0));
        assert(!lie_iq2_feature_graph_node(&r,NULL,arm!=0,args,12,grid,block,0));
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,NULL,12,grid,block,0));
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,NULL,block,0));
        assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,NULL,0));refusals+=5;
        r.storage_type=10;assert(!lie_iq2_feature_graph_node(&r,&b,arm!=0,args,12,grid,block,0));++refusals;
    }
    assert(refusals==156);
    printf("IQ2 feature-wide actual graph contract: %u refusals; no GPU work\n",refusals);
    return 0;
}
