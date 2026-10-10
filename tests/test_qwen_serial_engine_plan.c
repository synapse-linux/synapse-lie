/* SPDX-License-Identifier: MIT */
/* Pure admission/alias controls. No SDK, GPU, model forward or fit evidence. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cuda_qwen_serial_internal.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static lie_qwen_mlx_config config;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x7700;
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *p) {assert(p==catalogue);return &config;}
int main(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);
    assert(n && n<sizeof(data) && !ferror(f) && !fclose(f));assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&config,NULL)==LIE_OK);
    const int32_t opener[]={1000},assistant[]={1000,2000};
    lie_cuda_qwen_serial_cache_markers m={1,sizeof(m),1,2,opener,assistant};
    unsigned shapes=0;
    for(unsigned graphs=0;graphs<2;++graphs)for(unsigned twin=0;twin<2;++twin)for(unsigned depth=0;depth<=6;depth+=6) {
        lie_cuda_qwen_serial_engine_options o={.abi_version=1,.struct_bytes=sizeof(o),.graphs=graphs,
            .serial={.abi_version=1,.struct_bytes=sizeof(o.serial),.prefetch=1,
                .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),262144,depth,2048,8,UINT64_MAX,UINT64_MAX,UINT64_MAX}},
            .request={1,sizeof(o.request),512,2,.7}};
        lie_cuda_qwen_serial_engine_sizes s;
        assert(lie_cuda_qwen_serial_engine_plan(catalogue,&o,&m,twin,&s,NULL)==LIE_OK);
        assert(s.runtime_sdk_bytes_unknown==1 && s.include_twin==twin);
        assert(s.known_device_envelope_bytes==s.model.device_bytes+s.twin.device_bytes+s.cache.kept_peak_device_bytes);
        assert(s.known_pinned_envelope_bytes==s.model.pinned_bytes+s.twin.pinned_bytes);
        assert(s.known_metadata_envelope_bytes==s.model.metadata_bytes+s.twin.metadata_bytes+s.own_metadata_bytes+
            s.request_metadata_bytes+s.graph_metadata_bytes+s.fallback_metadata_bytes+s.cache.metadata_bytes+s.cache.kept_peak_metadata_bytes);
        assert(s.fallback_metadata_bytes==(twin?sizeof(lie_cuda_qwen_serial_fallback)+UINT64_C(262144)*4:0));
        assert(!!s.graph_metadata_bytes==graphs);
        lie_cuda_qwen_serial_engine_sizes saved=s;
        for(unsigned kind=0;kind<3;++kind) {
            lie_cuda_qwen_serial_engine_options bad=o;
            if(kind==0)bad.serial.resources.device_budget_bytes=s.known_device_envelope_bytes-1;
            if(kind==1)bad.serial.resources.pinned_budget_bytes=s.known_pinned_envelope_bytes-1;
            if(kind==2)bad.serial.resources.metadata_budget_bytes=s.known_metadata_envelope_bytes-1;
            assert(lie_cuda_qwen_serial_engine_plan(catalogue,&bad,&m,twin,&s,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&saved,&s,sizeof(s)));
        }
        o.serial.resources.device_budget_bytes=s.known_device_envelope_bytes;
        o.serial.resources.pinned_budget_bytes=s.known_pinned_envelope_bytes;
        o.serial.resources.metadata_budget_bytes=s.known_metadata_envelope_bytes;
        assert(lie_cuda_qwen_serial_engine_plan(catalogue,&o,&m,twin,&s,NULL)==LIE_OK);
        assert(lie_cuda_qwen_serial_engine_plan(catalogue,&o,&m,twin,(void *)&o,NULL)==LIE_INVALID);
        o.request.confidence=NAN;
        assert(lie_cuda_qwen_serial_engine_plan(catalogue,&o,&m,twin,&s,NULL)==LIE_INVALID);++shapes;
    }
    printf("CPU original serial engine envelope: %u shapes, exact ceilings and alias controls; no SDK/GPU/model qualification\n",shapes);
    return 0;
}
