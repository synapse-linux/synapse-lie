/* SPDX-License-Identifier: MIT */
/* Production collective bench option selection, without a model or CUDA run. */
#include "cuda_runtime_api.h"
#define main unused_cuda_bench_main
#define lie_qwen_capacity_prefill_rows_parse test_prefill_rows_parse
#include "../tools/cuda-bench.c"
#undef lie_qwen_capacity_prefill_rows_parse
#undef main

lie_status test_prefill_rows_parse(const char *value,uint32_t *rows,uint32_t *explicit_rows,lie_error *error) {
    (void)value;(void)error;
    *rows=2048;*explicit_rows=0;return LIE_OK;
}

static int selected(int argc,char **argv,uint32_t flow,uint32_t ssd) {
    struct bench_options o;
    if(!options(argc,argv,&o) || o.original_gdn!=flow || o.ple_on_ssd!=ssd || o.chunk!=2048)return 0;
    return 1;
}

int main(void) {
    char *default_flow[]={"bench","--model","model","--tokens","tokens","--plan-only","--chunk","2048"};
    char *eager[]={"bench","--model","model","--tokens","tokens","--plan-only","--chunk","2048","--gdn-flow","eager"};
    char *serial[]={"bench","--model","model","--tokens","tokens","--plan-only","--chunk","2048","--gdn-flow","serial"};
    char *collective[]={"bench","--model","model","--tokens","tokens","--plan-only","--chunk","2048","--gdn-flow","collective"};
    if(!selected(8,default_flow,2,1) || !selected(10,eager,0,0) ||
       !selected(10,serial,3,1) || !selected(10,collective,2,1)) {
        fputs("CUDA benchmark flow selection differs from the patched MLX recipe\n",stderr);
        return 1;
    }
    return 0;
}
