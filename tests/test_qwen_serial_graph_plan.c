/* SPDX-License-Identifier: MIT */
/* Original bucket/key boundaries only. No CUDA SDK, graph execution, tensor
 * contents, controller lifetime, model arithmetic or performance evidence. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_qwen_serial_graphs.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    const uint32_t cases[][3]={
        {1024,1,1024},{8192,8192,8192},{10000,8192,8192},{10000,8193,10000},
        {262144,1,8192},{262144,8192,8192},{262144,8193,16384},
        {262144,16384,16384},{262144,16385,32768},{262144,131073,262144},
        {262144,262144,262144},{1048576,524289,1048576},{INT32_MAX,INT32_MAX,INT32_MAX}
    };
    for(size_t i=0;i<sizeof(cases)/sizeof(*cases);++i) {
        uint32_t value=UINT32_MAX;
        assert(lie_cuda_qwen_serial_graph_bucket(cases[i][0],cases[i][1],&value,NULL)==LIE_OK && value==cases[i][2]);
    }
    const uint32_t bad[][2]={{0,1},{1,0},{8192,8193},{UINT32_MAX,1}};
    for(size_t i=0;i<sizeof(bad)/sizeof(*bad);++i) {
        uint32_t value=123;
        assert(lie_cuda_qwen_serial_graph_bucket(bad[i][0],bad[i][1],&value,NULL)==LIE_INVALID && value==123);
    }
    assert(lie_cuda_qwen_serial_graph_bucket(8192,1,NULL,NULL)==LIE_INVALID);
    const uint32_t capacities[]={1024,8192,10000,262144,1048576,INT32_MAX},buckets[]={1,1,2,6,8,19};
    const uint32_t rows[]={1,8,16};unsigned shapes=0;
    for(unsigned i=0;i<6;++i)for(unsigned j=0;j<3;++j)for(unsigned mtp=0;mtp<2;++mtp) {
        lie_cuda_qwen_serial_graph_layout q;
        assert(lie_cuda_qwen_serial_graph_plan(capacities[i],rows[j],mtp,&q,NULL)==LIE_OK);
        assert(q.capacity==capacities[i] && q.max_rows==rows[j] && q.has_mtp==mtp && q.buckets==buckets[i]);
        assert(q.entries==buckets[i]*rows[j]*(2+mtp) && q.metadata_bytes>q.entries*(2*sizeof(void *)+4*sizeof(uint32_t)));
        ++shapes;
    }
    lie_cuda_qwen_serial_graph_layout q;memset(&q,0x5a,sizeof(q));lie_cuda_qwen_serial_graph_layout saved=q;
    assert(lie_cuda_qwen_serial_graph_plan(8192,17,1,&q,NULL)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_qwen_serial_graph_plan(8192,0,1,&q,NULL)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_qwen_serial_graph_plan(8192,8,2,&q,NULL)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_qwen_serial_graph_plan(UINT32_MAX,8,1,&q,NULL)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_qwen_serial_graph_plan(1,8,1,&q,NULL)==LIE_INVALID && !memcmp(&q,&saved,sizeof(q)));
    assert(lie_cuda_qwen_serial_graph_plan(8192,8,1,NULL,NULL)==LIE_INVALID);
    printf("CPU serial graph plan: %u shapes and original bucket boundaries; metadata only, no SDK/GPU/model execution\n",shapes);
    return 0;
}
