/* SPDX-License-Identifier: MIT */
/* Config/admission and original prompt-loop decisions only, not inference or
 * runtime lifetimes. Warm-tail cases follow actual decode.warm's +18+1 code. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cuda_qwen_serial_prefill_internal.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qwen_mlx_config config;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x7600;
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *p) {assert(p==catalogue);return &config;}
static void trace(uint32_t rows,uint32_t prefill,uint32_t start,uint32_t has_keep,uint32_t keep,
    const uint32_t *stops,uint32_t n,const lie_qser_prefill_piece *expected,uint32_t steps) {
    for(uint32_t i=0;i<steps;++i) {
        lie_qser_prefill_piece p;assert(lie_qser_prefill_piece_plan(rows,prefill,start,has_keep,keep,stops,n,&p,NULL)==LIE_OK);
        assert(p.end==expected[i].end && p.point==expected[i].point && p.next_rows==expected[i].next_rows);
        assert(p.end>start && p.end-start<=prefill);start=p.end;
    }
    assert(start==rows);
}
int main(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);
    assert(n && n<sizeof(data) && !ferror(f) && !fclose(f));assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&config,NULL)==LIE_OK);
    const unsigned depths[]={0,6,15},bits[]={0,4,8};unsigned shapes=0;
    for(unsigned model_mtp=0;model_mtp<2;++model_mtp)for(unsigned d=0;d<3;++d)for(unsigned b=0;b<3;++b)for(unsigned twin=0;twin<2;++twin) {
        config.mtp_layers=model_mtp;
        lie_cuda_qwen_serial_options o={.abi_version=1,.struct_bytes=sizeof(o),.prefetch=1,
            .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),262144,depths[d],2048,bits[b],UINT64_MAX,UINT64_MAX,UINT64_MAX}};
        lie_cuda_qwen_serial_sizes owner;lie_cuda_qwen_serial_prefill_sizes s;
        assert(lie_cuda_qwen_serial_plan(catalogue,&o,twin,&owner,NULL)==LIE_OK);
        assert(lie_cuda_qwen_serial_prefill_plan(catalogue,&o,twin,131072,3,&s,NULL)==LIE_OK);
        assert(s.logits_bytes==(uint64_t)config.vocab*2 && s.last_streams_bytes==(uint64_t)config.hidden*config.hc_streams*2);
        assert(s.device_bytes==s.logits_bytes+2*s.last_streams_bytes && s.metadata_bytes>=UINT64_C(131072)*4+12);
        lie_cuda_qwen_serial_prefill_sizes saved=s;lie_cuda_qwen_serial_options bad=o;
        bad.resources.device_budget_bytes=owner.device_bytes+s.device_bytes-1;
        assert(lie_cuda_qwen_serial_prefill_plan(catalogue,&bad,twin,131072,3,&s,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&saved,&s,sizeof(s)));
        bad=o;bad.resources.metadata_budget_bytes=owner.metadata_bytes+s.metadata_bytes-1;
        assert(lie_cuda_qwen_serial_prefill_plan(catalogue,&bad,twin,131072,3,&s,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&saved,&s,sizeof(s)));
        assert(lie_cuda_qwen_serial_prefill_plan(catalogue,&o,twin,0,0,&s,NULL)==LIE_INVALID && !memcmp(&saved,&s,sizeof(s)));
        assert(lie_cuda_qwen_serial_prefill_plan(catalogue,&o,twin,262145,0,&s,NULL)==LIE_INVALID && !memcmp(&saved,&s,sizeof(s)));++shapes;
    }
    const lie_qser_prefill_piece warm[]={{2048,0,19},{2067,2066,0}},clipped[]={{9,8,0}},single[]={{1,1,0}};
    trace(2067,2048,0,1,2066,NULL,0,warm,2);trace(9,64,0,1,8,NULL,0,clipped,1);trace(1,64,0,1,1,NULL,0,single,1);
    const lie_qser_prefill_piece interior[]={{8,0,8},{16,10,8},{24,0,0}},shortened[]={{8,0,8},{10,10,8},{16,16,8},{24,0,0}};
    const uint32_t stop16[]={16};trace(24,8,0,1,10,NULL,0,interior,3);trace(24,8,0,1,10,stop16,1,shortened,4);
    const uint32_t stops[]={3,9};const lie_qser_prefill_piece callbacks[]={{3,3,8},{9,9,6},{15,0,0}};
    trace(15,8,0,0,0,stops,2,callbacks,3);
    const uint32_t resume_stops[]={17,24};const lie_qser_prefill_piece resumed[]={{17,17,8},{24,24,1},{25,0,0}};
    trace(25,8,10,1,10,resume_stops,2,resumed,3);
    lie_qser_prefill_piece p={99,98,97},saved=p;const uint32_t duplicate[]={3,3};
    assert(lie_qser_prefill_piece_plan(15,8,0,0,0,duplicate,2,&p,NULL)==LIE_INVALID && !memcmp(&p,&saved,sizeof(p)));
    assert(lie_qser_prefill_piece_plan(15,8,15,0,0,NULL,0,&p,NULL)==LIE_INVALID && !memcmp(&p,&saved,sizeof(p)));
    printf("CPU serial prefill plan: %u shapes and seven original piece traces; metadata only, no SDK/GPU/model/lifecycle qualification\n",shapes);
    return 0;
}
