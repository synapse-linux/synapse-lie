/* SPDX-License-Identifier: MIT */
/* Real resource/control metadata over a config-only catalogue. No SDK/GPU,
 * model weights, allocation endpoints, inference or completed State evidence. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_qwen_serial.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qwen_mlx_config config;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x7200;
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *p) {assert(p==catalogue);return &config;}
static void refuse(const lie_cuda_qwen_serial_options *o,uint32_t twin,lie_status reason) {
    lie_cuda_qwen_serial_sizes out;memset(&out,0x5a,sizeof(out));lie_cuda_qwen_serial_sizes old=out;
    assert(lie_cuda_qwen_serial_plan(catalogue,o,twin,&out,NULL)==reason && !memcmp(&out,&old,sizeof(out)));
}
int main(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);
    assert(n && n<sizeof(data) && !ferror(f) && !fclose(f));assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&config,NULL)==LIE_OK);
    const unsigned depths[]={0,6,15},bits[]={0,4,8},prompt[]={4,64,8192};unsigned shapes=0;
    for(unsigned mtp=0;mtp<2;++mtp)for(unsigned d=0;d<3;++d)for(unsigned b=0;b<3;++b)for(unsigned r=0;r<3;++r) {
        config.mtp_layers=mtp;
        lie_cuda_qwen_serial_options o={.abi_version=1,.struct_bytes=sizeof(o),.prefetch=1,
            .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),262144,depths[d],prompt[r],bits[b],UINT64_MAX,UINT64_MAX,UINT64_MAX}};
        lie_cuda_qwen_serial_sizes s,t;assert(lie_cuda_qwen_serial_plan(catalogue,&o,0,&s,NULL)==LIE_OK);
        assert(lie_cuda_qwen_serial_plan(catalogue,&o,1,&t,NULL)==LIE_OK);
        assert(s.resources.state.state.initial_capacity==262144 && t.resources.state.state.initial_capacity==262144);
        assert(s.device_bytes==s.resources.device_bytes+s.controls_bytes+s.temporary_bytes && s.pinned_bytes==s.resources.pinned_bytes+4);
        unsigned decode=depths[d]+1<8?8:depths[d]+1;
        assert(s.metadata_bytes>s.resources.metadata_bytes && s.max_rows==(prompt[r]>decode?prompt[r]:decode));
        assert(!t.resources.buffers.present[0] && !t.resources.buffers.present[1] && !t.resources.buffers.present[2]);
        assert(s.resources.buffers.present[LIE_QWB_DRAFT]==mtp && !t.resources.buffers.present[LIE_QWB_DRAFT]);
        assert(t.controls_bytes && t.device_bytes>t.resources.device_bytes && t.pinned_bytes==4);
        for(unsigned kind=0;kind<3;++kind) {
            lie_cuda_qwen_serial_options bad=o;
            if(kind==0)bad.resources.device_budget_bytes=s.device_bytes-1;
            if(kind==1)bad.resources.pinned_budget_bytes=s.pinned_bytes-1;
            if(kind==2)bad.resources.metadata_budget_bytes=s.metadata_bytes-1;
            refuse(&bad,0,LIE_RESOURCE_LIMIT);
        }
        lie_cuda_qwen_serial_options bad=o;bad.prefetch=2;refuse(&bad,0,LIE_INVALID);
        bad=o;bad.resources.depth=16;refuse(&bad,0,LIE_INVALID);bad=o;bad.struct_bytes--;refuse(&bad,0,LIE_INVALID);
        refuse(&o,2,LIE_INVALID);++shapes;
    }
    lie_cuda_qwen_serial_options o={.abi_version=1,.struct_bytes=sizeof(o),.prefetch=1,
        .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),1024,6,64,0,UINT64_MAX,UINT64_MAX,UINT64_MAX}};
    lie_qwen_mlx_config saved=config;config.heads=25;refuse(&o,0,LIE_UNSUPPORTED);config=saved;
    assert(lie_cuda_qwen_serial_plan(catalogue,&o,0,(lie_cuda_qwen_serial_sizes *)&config,NULL)==LIE_UNSUPPORTED && !memcmp(&config,&saved,sizeof(config)));
    assert(lie_cuda_qwen_serial_plan(catalogue,&o,0,(lie_cuda_qwen_serial_sizes *)&o,NULL)==LIE_INVALID);
    printf("CPU serial controller plan: %u shapes, full-capacity State and finite family/control reservations; metadata only, no SDK/GPU/model arithmetic\n",shapes);
    return 0;
}
