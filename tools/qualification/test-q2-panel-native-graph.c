/* SPDX-License-Identifier: MIT */
#include "q2-panel-native-graph.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    uintptr_t pointers[5]={0x40000000,0x2000,0x8000,0x100000,0};
    uint32_t scalar[9]={768,2560,3,32,2560,7680,2560,10,1};
    void *args[14];
    for(unsigned i=0;i<4;++i)args[i]=&pointers[i];
    for(unsigned i=0;i<9;++i)args[4+i]=&scalar[i];
    args[13]=&pointers[4];
    lie_q2_panel_native_graph_binding b={(void*)pointers[0],(void*)pointers[1],
        (void*)pointers[2],(void*)pointers[3],330301440,11520,40,102400};
    uint32_t grid[3]={640,1,2},block[3]={32,8,1};
    assert(lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));
    unsigned refusals=0;
    for(unsigned i=0;i<14;++i) {
        void *saved=args[i];args[i]=NULL;
        assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));++refusals;
        args[i]=saved;
        if(i<4||i==13) {
            uintptr_t *p=saved;*p^=4;
            assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));++refusals;*p^=4;
        } else {
            uint32_t *p=saved;*p^=1;
            assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));++refusals;*p^=1;
        }
    }
    for(unsigned i=0;i<3;++i) {
        ++grid[i];assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));++refusals;--grid[i];
        ++block[i];assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,0));++refusals;--block[i];
    }
    assert(!lie_q2_panel_native_graph_node(&b,args,13,grid,block,0));++refusals;
    assert(!lie_q2_panel_native_graph_node(&b,args,14,grid,block,1));++refusals;
    for(unsigned i=0;i<4;++i) {
        lie_q2_panel_native_graph_binding bad=b;
        if(i==0)--bad.weight_bytes;
        if(i==1)--bad.input_bytes;
        if(i==2)--bad.id_bytes;
        if(i==3)--bad.output_bytes;
        assert(!lie_q2_panel_native_graph_node(&bad,args,14,grid,block,0));++refusals;
    }
    assert(refusals==40);
    printf("{\"passed\":true,\"GPU_used\":false,\"refusals\":%u,\"arguments\":14}\n",refusals);
}
