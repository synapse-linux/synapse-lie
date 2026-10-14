/* SPDX-License-Identifier: MIT */
/* Original Q8_0 decode weights: same numerical kernel, mapped GGUF versus
 * untimed HIP copy. Run only inside a separately admitted GPU window. */
#include <hip/hip_runtime.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "lie/gguf.h"
#include "../src/models/glm53/qwen_quant_internal.h"

static void require(bool okay,const char *where) {
    if(okay)return;
    std::fprintf(stderr,"%s\n",where);
    std::exit(2);
}
static void hip(hipError_t code,const char *where) {
    if(code==hipSuccess)return;
    std::fprintf(stderr,"%s: %s\n",where,hipGetErrorString(code));
    std::exit(2);
}
static void lie(lie_status code,const lie_error &error,const char *where) {
    if(code==LIE_OK)return;
    std::fprintf(stderr,"%s: %s (status %d)\n",where,error.message,int(code));
    std::exit(2);
}
static double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
}
struct Weight {
    std::string name;
    const void *host=nullptr,*mapped=nullptr;
    void *copy=nullptr;
    size_t bytes=0;
};
struct Group {
    const char *role;
    std::vector<unsigned> layers;
    unsigned k,m;
    bool global=false;
};
static void launch(hipStream_t stream,const Weight &weight,bool copied,
    const void *packed,const int32_t *zero_id,float *output,
    unsigned k,unsigned m) {
    hip(static_cast<hipError_t>(lie_glm53_qwen_project_launch(stream,
        copied?weight.copy:weight.mapped,packed,zero_id,output,8,k,m,1)),
        "Q8 original vector launch");
}
static void run_group(const Group &group,const lie_gguf_catalog *catalog,
    const lie_gguf_payload *payload,const unsigned char *mapped_base,
    const unsigned char *host_base,hipStream_t stream) {
    const size_t expected=(size_t)group.m*(group.k/32)*34;
    std::vector<Weight> weights(group.layers.size());
    std::vector<float> input(group.k);
    for(size_t i=0;i<input.size();++i)
        input[i]=float(int((i*37)%997)-498)*0.001f;
    float *device_input=nullptr,*mapped_output=nullptr,*copy_output=nullptr;
    void *packed=nullptr;
    int32_t *zero_id=nullptr;
    hip(hipMalloc(&device_input,input.size()*sizeof(float)),"allocate Q8 input");
    hip(hipMalloc(&packed,(group.k/32)*36),"allocate Q8 packed input");
    hip(hipMalloc(&zero_id,sizeof(int32_t)),"allocate zero ID");
    hip(hipMalloc(&mapped_output,group.m*sizeof(float)),"allocate mapped output");
    hip(hipMalloc(&copy_output,group.m*sizeof(float)),"allocate copied output");
    hip(hipMemcpyAsync(device_input,input.data(),input.size()*sizeof(float),
        hipMemcpyHostToDevice,stream),"upload Q8 input");
    hip(hipMemsetAsync(zero_id,0,sizeof(int32_t),stream),"zero Q8 ID");
    hip(static_cast<hipError_t>(lie_glm53_qwen_pack_launch(stream,device_input,
        packed,group.k)),"pack original Q8_1 activation");
    hip(hipStreamSynchronize(stream),"prepare Q8 input");

    double clone_ms=0;
    for(size_t i=0;i<weights.size();++i) {
        Weight &w=weights[i];
        w.name=group.global?std::string(group.role)+".weight":
            "blk."+std::to_string(group.layers[i])+"."+group.role+".weight";
        const lie_gguf_tensor *tensor=lie_gguf_tensor_find(catalog,w.name.c_str());
        require(tensor && tensor->type==8 && tensor->rank==2 &&
                tensor->ne[0]==group.k && tensor->ne[1]==group.m &&
                tensor->bytes==expected,"Unexpected original Q8 tensor geometry");
        lie_error error={};
        lie(lie_gguf_payload_tensor(payload,w.name.c_str(),&w.host,&w.bytes,
            &error),error,"locate original Q8 tensor");
        require(w.bytes==expected,"Original Q8 payload size changed");
        const size_t offset=static_cast<const unsigned char *>(w.host)-host_base;
        w.mapped=mapped_base+offset;
        const auto start=std::chrono::steady_clock::now();
        hip(hipMalloc(&w.copy,w.bytes),"allocate Q8 weight copy");
        hip(hipMemcpyAsync(w.copy,w.host,w.bytes,hipMemcpyHostToDevice,stream),
            "copy original Q8 bytes");
        hip(hipStreamSynchronize(stream),"finish original Q8 copy");
        clone_ms+=milliseconds(start);
    }
    std::printf("{\"event\":\"q8_placement_setup\",\"role\":\"%s\","
        "\"tensors\":%zu,\"bytes_per_tensor\":%zu,\"copied_bytes\":%zu,"
        "\"allocation_and_copy_ms\":%.9g}\n",group.role,weights.size(),
        expected,weights.size()*expected,clone_ms);

    std::vector<float> a(group.m),b(group.m);
    for(const Weight &w:weights) {
        launch(stream,w,false,packed,zero_id,mapped_output,group.k,group.m);
        hip(hipMemcpyAsync(a.data(),mapped_output,a.size()*sizeof(float),
            hipMemcpyDeviceToHost,stream),"download mapped Q8 output");
        hip(hipStreamSynchronize(stream),"finish mapped Q8 output");
        launch(stream,w,true,packed,zero_id,copy_output,group.k,group.m);
        hip(hipMemcpyAsync(b.data(),copy_output,b.size()*sizeof(float),
            hipMemcpyDeviceToHost,stream),"download copied Q8 output");
        hip(hipStreamSynchronize(stream),"finish copied Q8 output");
        require(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)),
            "Mapped and copied Q8 outputs differ");
        std::printf("{\"event\":\"q8_placement_exact\",\"tensor\":\"%s\","
            "\"output_values\":%u,\"changed_values\":0}\n",
            w.name.c_str(),group.m);
    }

    hipEvent_t start=nullptr,stop=nullptr;
    hip(hipEventCreate(&start),"create Q8 start event");
    hip(hipEventCreate(&stop),"create Q8 stop event");
    for(unsigned round=0;round<9;++round)for(unsigned order=0;order<2;++order) {
        const bool copied=(round+order)&1;
        float *output=copied?copy_output:mapped_output;
        hip(hipEventRecord(start,stream),"start Q8 timing");
        for(size_t i=0;i<weights.size();++i)
            launch(stream,weights[(i+round)%weights.size()],copied,
                packed,zero_id,output,group.k,group.m);
        hip(hipEventRecord(stop,stream),"stop Q8 timing");
        hip(hipEventSynchronize(stop),"finish Q8 timing");
        float elapsed=0;
        hip(hipEventElapsedTime(&elapsed,start,stop),"read Q8 timing");
        std::printf("{\"event\":\"q8_placement_timing\",\"role\":\"%s\","
            "\"round\":%u,\"order\":%u,\"arm\":\"%s\",\"warmup\":%s,"
            "\"kernels\":%zu,\"weight_bytes\":%zu,\"elapsed_ms\":%.9g}\n",
            group.role,round,order,copied?"copied":"mapped",
            round<2?"true":"false",weights.size(),weights.size()*expected,elapsed);
    }
    hip(hipEventDestroy(start),"destroy Q8 start event");
    hip(hipEventDestroy(stop),"destroy Q8 stop event");
    for(Weight &w:weights)hip(hipFree(w.copy),"free Q8 weight copy");
    hip(hipFree(device_input),"free Q8 input");
    hip(hipFree(packed),"free Q8 packed input");
    hip(hipFree(zero_id),"free Q8 zero ID");
    hip(hipFree(mapped_output),"free mapped Q8 output");
    hip(hipFree(copy_output),"free copied Q8 output");
}
int main(int argc,char **argv) {
    require(argc==2,"Usage: test_glm53_q8_placement_gpu ORIGINAL_GGUF");
    lie_error error={};
    lie_gguf_catalog *catalog=nullptr;
    lie(lie_gguf_catalog_open(argv[1],&catalog,&error),error,"open GGUF catalog");
    lie_gguf_payload *payload=nullptr;
    lie(lie_gguf_payload_open(catalog,&payload,&error),error,"map original GGUF");
    size_t bytes=0;
    const void *host=lie_gguf_payload_data(payload,&bytes);
    require(host && bytes>0,"Missing original GGUF payload");
    const auto register_start=std::chrono::steady_clock::now();
    hip(hipHostRegister(const_cast<void *>(host),bytes,hipHostRegisterMapped),
        "register original GGUF mapping");
    void *mapped=nullptr;
    hip(hipHostGetDevicePointer(&mapped,const_cast<void *>(host),0),
        "obtain mapped GGUF device view");
    const double register_ms=milliseconds(register_start);
    hipStream_t stream=nullptr;
    hip(hipStreamCreate(&stream),"create Q8 stream");
    std::printf("{\"event\":\"q8_placement_registration\","
        "\"mapping_bytes\":%zu,\"registration_ms\":%.9g}\n",bytes,register_ms);
    const unsigned char *mapped_base=static_cast<const unsigned char *>(mapped);
    const unsigned char *host_base=static_cast<const unsigned char *>(host);
    const std::array<Group,7> groups={{
        {"kda_output",{0,1,2,4},8192,4096},
        {"kda_v",{0,1,2,4},4096,8192},
        {"attn_output",{3,7,11,15},16384,4096},
        {"ffn_gate_shexp",{3,4,5,6,7},4096,2048},
        {"ffn_up_shexp",{3,4,5,6,7},4096,2048},
        {"ffn_down_shexp",{3,4,5,6,7},2048,4096},
        {"output",{0},4096,154880,true}}};
    size_t tensor_count=0;
    for(const Group &group:groups) {
        run_group(group,catalog,payload,mapped_base,host_base,stream);
        tensor_count+=group.layers.size();
    }
    lie(lie_gguf_payload_check_identity(payload,&error),error,
        "verify original GGUF identity");
    hip(hipStreamDestroy(stream),"destroy Q8 stream");
    hip(hipHostUnregister(const_cast<void *>(host)),"unregister original GGUF");
    lie_gguf_payload_close(&payload);
    lie_gguf_catalog_close(&catalog);
    std::printf("{\"event\":\"q8_placement_complete\","
        "\"original_weights\":true,\"tensor_count\":%zu,"
        "\"exact_output_pairs\":%zu,\"timing_samples\":%zu}\n",
        tensor_count,tensor_count,groups.size()*18);
    return 0;
}
