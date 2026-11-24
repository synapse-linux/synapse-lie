/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_NATIVE_GRAPH_H
#define LIE_QUALIFY_Q2_PANEL_NATIVE_GRAPH_H
#include "q2-panel-native-decode-probe.h"
#include "lie/gguf.h"
#include <string.h>
typedef struct {
    const void *weights,*input;
    const int32_t *ids;
    float *output;
    size_t weight_bytes,input_bytes,id_bytes,output_bytes;
} lie_q2_panel_native_graph_binding;
/* Pure graph-kernarg/borrowed-span checking, not GPU or model admission. */
static inline bool lie_q2_panel_native_graph_node(
        const lie_q2_panel_native_graph_binding *b,void *const *args,size_t count,
        const uint32_t grid[3],const uint32_t block[3],size_t lds) {
    if(!b||!args||count!=14||!grid||!block||lds||
       b->weight_bytes!=330301440||b->input_bytes!=11520||
       b->id_bytes!=40||b->output_bytes!=102400||
       grid[0]!=640||grid[1]!=1||grid[2]!=2||
       block[0]!=32||block[1]!=8||block[2]!=1)return false;
    const uintptr_t base[4]={(uintptr_t)b->weights,(uintptr_t)b->input,
        (uintptr_t)b->ids,(uintptr_t)b->output};
    const size_t bytes[4]={b->weight_bytes,b->input_bytes,b->id_bytes,b->output_bytes};
    for(unsigned i=0;i<4;++i) {
        if(!base[i]||(base[i]&3)||base[i]>UINTPTR_MAX-bytes[i])return false;
        for(unsigned j=0;j<i;++j)
            if(!(base[i]+bytes[i]<=base[j]||base[j]+bytes[j]<=base[i]))return false;
    }
    const uint32_t scalar[9]={768,2560,3,32,2560,7680,2560,10,1};
    for(unsigned i=0;i<14;++i) {
        if(!args[i])return false;
        if(i<4||i==13) {
            uintptr_t actual=0;
            memcpy(&actual,args[i],sizeof actual);
            if(actual!=(i<4?base[i]:0))return false;
        } else {
            uint32_t actual=0;
            memcpy(&actual,args[i],sizeof actual);
            if(actual!=scalar[i-4])return false;
        }
    }
    return true;
}
#endif
