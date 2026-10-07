/* SPDX-License-Identifier: MIT */
/* Real snapshot reservation metadata over the config-only catalogue. No CUDA
 * SDK, weights, arithmetic, completed State, prefix-copy or lifecycle evidence. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_qwen_serial_kept.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qwen_mlx_config config;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x7500;
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *p) {assert(p==catalogue);return &config;}
static void refuse(const lie_cuda_qwen_serial_options *o,uint32_t twin,uint32_t mtp,lie_status reason) {
    lie_cuda_qwen_serial_kept_sizes value;memset(&value,0x5a,sizeof(value));lie_cuda_qwen_serial_kept_sizes saved=value;
    assert(lie_cuda_qwen_serial_kept_plan(catalogue,o,twin,mtp,&value,NULL)==reason && !memcmp(&value,&saved,sizeof(value)));
}
int main(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);
    assert(n && n<sizeof(data) && !ferror(f) && !fclose(f));assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&config,NULL)==LIE_OK);
    const unsigned depths[]={0,6,15},bits[]={0,4,8};unsigned shapes=0;
    for(unsigned model_mtp=0;model_mtp<2;++model_mtp)for(unsigned d=0;d<3;++d)for(unsigned b=0;b<3;++b) {
        config.mtp_layers=model_mtp;
        lie_cuda_qwen_serial_options o={.abi_version=1,.struct_bytes=sizeof(o),.prefetch=1,
            .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),262144,depths[d],64,bits[b],UINT64_MAX,UINT64_MAX,UINT64_MAX}};
        for(unsigned twin=0;twin<2;++twin)for(unsigned mtp=0;mtp<2;++mtp) {
            if(mtp && (twin || !model_mtp)) {refuse(&o,twin,mtp,LIE_INVALID);continue;}
            lie_cuda_qwen_serial_sizes owner;lie_cuda_qwen_serial_kept_sizes s;
            assert(lie_cuda_qwen_serial_plan(catalogue,&o,twin,&owner,NULL)==LIE_OK);
            assert(lie_cuda_qwen_serial_kept_plan(catalogue,&o,twin,mtp,&s,NULL)==LIE_OK);
            assert(s.recurrent_bytes==owner.resources.state.state.rec.bytes/2 && s.convolution_bytes==owner.resources.state.state.conv.bytes);
            assert(s.ple_tail_bytes==owner.resources.state.state.ple_tail.bytes && s.tail_bytes==(mtp?(uint64_t)config.hidden*config.hc_streams*2:0));
            assert(s.device_bytes==s.recurrent_bytes+s.convolution_bytes+s.ple_tail_bytes+s.tail_bytes && s.metadata_bytes);
            assert(s.device_bytes<owner.resources.state.initial_device_bytes);
            lie_cuda_qwen_serial_options bad=o;bad.resources.device_budget_bytes=owner.device_bytes+s.device_bytes-1;refuse(&bad,twin,mtp,LIE_RESOURCE_LIMIT);
            bad=o;bad.resources.metadata_budget_bytes=owner.metadata_bytes+s.metadata_bytes-1;refuse(&bad,twin,mtp,LIE_RESOURCE_LIMIT);++shapes;
        }
        refuse(&o,2,0,LIE_INVALID);refuse(&o,0,2,LIE_INVALID);
    }
    printf("CPU serial kept plan: %u shapes, one recurrent bank/conv/PLE/tail and no KV clone; metadata only, no SDK/GPU/model\n",shapes);
    return 0;
}
