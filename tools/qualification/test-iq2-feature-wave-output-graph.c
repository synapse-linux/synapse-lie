/* SPDX-License-Identifier: MIT */
#include "iq2-feature-wave-output-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    int memory=0;
    lie_qwen_routed_bindings b={&memory,&memory,&memory,NULL,NULL,
        &memory,&memory,&memory,&memory,&memory,NULL};
    unsigned refusals=0,valid=0;
    for(unsigned width=64;width<=128;width*=2)for(unsigned changed=0;changed<2;++changed) {
        lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,width,273,640,2560,false};
        uintptr_t values[12]={(uintptr_t)b.weights,(uintptr_t)b.input,(uintptr_t)b.tiles,
            (uintptr_t)b.bounds,(uintptr_t)b.rows_in,(uintptr_t)b.rows_out,0,
            (uintptr_t)b.output,0,640,2560,(uintptr_t)b.up};
        void *args[12];for(unsigned i=0;i<12;++i)args[i]=&values[i];
        uint32_t grid[3]={width==128?5u:10u,273,1},block[3]={256,1,1};
        if(width==64 && changed) {
            assert(!lie_iq2_wave_output_graph_node(&r,&b,true,args,12,grid,block,0));
            ++refusals;continue;
        }
        assert(lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,0));++valid;
        for(unsigned i=0;i<12;++i) {
            uintptr_t old=values[i];values[i]^=1;
            assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,0));++refusals;
            values[i]=old;args[i]=NULL;
            assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,0));++refusals;
            args[i]=&values[i];
        }
        for(unsigned i=0;i<6;++i) {
            uint32_t *dimension=i<3?&grid[i]:&block[i-3],old=*dimension;*dimension=old+1;
            assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,0));++refusals;
            *dimension=old;
        }
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,11,grid,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,13,grid,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,4));refusals+=3;
        assert(!lie_iq2_wave_output_graph_node(NULL,&b,changed!=0,args,12,grid,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,NULL,changed!=0,args,12,grid,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,NULL,12,grid,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,NULL,block,0));
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,NULL,0));refusals+=5;
        r.storage_type=10;
        assert(!lie_iq2_wave_output_graph_node(&r,&b,changed!=0,args,12,grid,block,0));++refusals;
    }
    assert(valid==3 && refusals==118);
    printf("CPU wave-output graph: %u valid roles, %u refusals; no GPU work\n",valid,refusals);
    return 0;
}
