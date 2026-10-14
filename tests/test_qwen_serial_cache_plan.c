/* SPDX-License-Identifier: MIT */
/* Original serial key/marker decisions and admission only. No model forward,
 * prefix residency, cache lifecycle, SDK or numerical qualification. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "cuda_qwen_serial_cache_internal.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static lie_qwen_mlx_config config;
static const lie_qwen_model_weights *const catalogue=(const lie_qwen_model_weights *)(uintptr_t)0x7700;
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *p) {assert(p==catalogue);return &config;}
int main(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);
    assert(n && n<sizeof(data) && !ferror(f) && !fclose(f));assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&config,NULL)==LIE_OK);
    const unsigned depths[]={0,6,15},bits[]={0,4,8};unsigned shapes=0;
    const int32_t opener[]={1000},assistant[]={1000,2000};lie_cuda_qwen_serial_cache_markers m={1,sizeof(m),1,2,opener,assistant};
    for(unsigned mtp=0;mtp<2;++mtp)for(unsigned d=0;d<3;++d)for(unsigned b=0;b<3;++b) {
        config.mtp_layers=mtp;
        lie_cuda_qwen_serial_options o={.abi_version=1,.struct_bytes=sizeof(o),.prefetch=1,
            .resources={1,sizeof(lie_cuda_qwen_serial_resource_options),262144,depths[d],2048,bits[b],UINT64_MAX,UINT64_MAX,UINT64_MAX}};
        lie_cuda_qwen_serial_cache_sizes s;lie_cuda_qwen_serial_kept_sizes kept;lie_cuda_qwen_serial_sizes owner;
        assert(lie_cuda_qwen_serial_cache_plan(catalogue,&o,&m,&s,NULL)==LIE_OK);
        assert(lie_cuda_qwen_serial_kept_plan(catalogue,&o,0,mtp,&kept,NULL)==LIE_OK && lie_cuda_qwen_serial_plan(catalogue,&o,0,&owner,NULL)==LIE_OK);
        assert(s.kept_peak_device_bytes==5*kept.device_bytes && s.kept_peak_metadata_bytes==5*kept.metadata_bytes);
        assert(s.metadata_bytes>=UINT64_C(262144)*21+12);
        lie_cuda_qwen_serial_cache_sizes saved=s;lie_cuda_qwen_serial_options bad=o;
        bad.resources.device_budget_bytes=owner.device_bytes+s.kept_peak_device_bytes-1;
        assert(lie_cuda_qwen_serial_cache_plan(catalogue,&bad,&m,&s,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&saved,&s,sizeof(s)));
        bad=o;bad.resources.metadata_budget_bytes=owner.metadata_bytes+s.metadata_bytes+s.kept_peak_metadata_bytes-1;
        assert(lie_cuda_qwen_serial_cache_plan(catalogue,&bad,&m,&s,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&saved,&s,sizeof(s)));++shapes;
    }
    const int32_t a[]={1,2},b[]={1,2,3,4},c[]={1,2,9},d[]={1,2,3},full[]={1,2,3,4,5},miss[]={5};
    lie_qser_cache_entry entries[5]={{.count=2,.ids=(int32_t *)a},{.count=4,.ids=(int32_t *)b},
        {.count=3,.ids=(int32_t *)c},{.count=3,.ids=(int32_t *)d},{.count=4,.ids=(int32_t *)b}};
    const uint32_t keys[]={0,2,1,3};uint32_t next[4]={99,98,97,96};
    assert(lie_qser_cache_longest(entries,keys,4,full,5)==1);
    assert(lie_qser_cache_ancestors(entries,keys,4,1,next)==3 && next[0]==0 && next[1]==3 && next[2]==1);
    assert(lie_qser_cache_longest(entries,keys,4,b,4)==3);
    assert(lie_qser_cache_longest(entries,keys,4,miss,1)==UINT32_MAX && lie_qser_cache_ancestors(entries,keys,4,UINT32_MAX,next)==0);
    const uint32_t tied[]={4,1};assert(lie_qser_cache_longest(entries,tied,2,full,5)==4);
    int32_t prompt[600]={0};uint8_t match[600];int64_t points[2];uint32_t count;
    prompt[0]=1000;prompt[1]=1;prompt[257]=1000;prompt[258]=1;prompt[513]=1000;prompt[514]=2000;
    assert(lie_qser_cache_points(&m,prompt,600,match,sizeof(match),points,&count,NULL)==LIE_OK && count==2 && points[0]==257 && points[1]==513);
    prompt[513]=prompt[514]=0;prompt[500]=1000;prompt[501]=2000;
    assert(lie_qser_cache_points(&m,prompt,600,match,sizeof(match),points,&count,NULL)==LIE_OK && count==1 && points[0]==257);
    prompt[500]=prompt[501]=0;prompt[50]=1000;prompt[51]=2000;
    assert(lie_qser_cache_points(&m,prompt,600,match,sizeof(match),points,&count,NULL)==LIE_OK && count==0);
    memset(prompt,0,sizeof(prompt));prompt[300]=1000;prompt[301]=2000;m.opener_count=0;
    assert(lie_qser_cache_points(&m,prompt,600,match,sizeof(match),points,&count,NULL)==LIE_OK && count==1 && points[0]==300);
    m.assistant_count=0;assert(lie_qser_cache_points(&m,prompt,600,match,sizeof(match),points,&count,NULL)==LIE_OK && count==0);
    m.assistant_count=2;points[0]=91;points[1]=92;count=93;
    assert(lie_qser_cache_points(&m,prompt,600,match,1,points,&count,NULL)==LIE_RESOURCE_LIMIT && count==93 && points[0]==91 && points[1]==92);
    printf("CPU serial cache plan: %u shapes, strict-prefix/ancestor/tie decisions and original marker cases; metadata only, no SDK/GPU/model/cache lifecycle\n",shapes);
    return 0;
}
